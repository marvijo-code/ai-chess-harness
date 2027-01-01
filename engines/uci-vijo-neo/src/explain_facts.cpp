#include "explain_facts.hpp"

#include "bitboard.hpp"
#include "movegen.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace vijo {

namespace {

constexpr int PIECE_VAL[PIECE_TYPE_NB] = {0, 100, 320, 330, 500, 950, 20000};
constexpr int PHASE_WEIGHT[PIECE_TYPE_NB] = {0, 0, 1, 1, 2, 4, 0};
constexpr Bitboard CENTER_BB =
    bb::square_bb(SQ_D4) | bb::square_bb(SQ_E4) |
    bb::square_bb(SQ_D5) | bb::square_bb(SQ_E5);

constexpr int MATE_MARGIN_CAP = 10000;
constexpr int THREAT_SEE_THRESHOLD_CP = 150;

char piece_letter(PieceType pt) {
    switch (pt) {
        case KNIGHT: return 'N';
        case BISHOP: return 'B';
        case ROOK:   return 'R';
        case QUEEN:  return 'Q';
        case KING:   return 'K';
        default:     return '\0';
    }
}

Bitboard slider_attacks_for(PieceType pt, Square s, Bitboard occ) {
    switch (pt) {
        case BISHOP: return bb::bishop_attacks(s, occ);
        case ROOK:   return bb::rook_attacks(s, occ);
        case QUEEN:  return bb::queen_attacks(s, occ);
        default:     return 0;
    }
}

Bitboard attacks_from(PieceType pt, Color c, Square s, Bitboard occ) {
    switch (pt) {
        case PAWN:   return bb::PAWN_ATTACKS[c][s];
        case KNIGHT: return bb::KNIGHT_ATTACKS[s];
        case BISHOP: return bb::bishop_attacks(s, occ);
        case ROOK:   return bb::rook_attacks(s, occ);
        case QUEEN:  return bb::queen_attacks(s, occ);
        case KING:   return bb::KING_ATTACKS[s];
        default:     return 0;
    }
}

Bitboard attackers_by(const Position& pos, Square sq, Color by) {
    Bitboard occ = pos.pieces();
    return (bb::PAWN_ATTACKS[~by][sq] & pos.pieces(by, PAWN)) |
           (bb::KNIGHT_ATTACKS[sq] & pos.pieces(by, KNIGHT)) |
           (bb::KING_ATTACKS[sq] & pos.pieces(by, KING)) |
           (bb::bishop_attacks(sq, occ) & pos.pieces(by, BISHOP, QUEEN)) |
           (bb::rook_attacks(sq, occ) & pos.pieces(by, ROOK, QUEEN));
}

int min_attacker_value(const Position& pos, Square sq, Color by) {
    Bitboard atk = attackers_by(pos, sq, by);
    if (!atk) return 0;
    for (int pt = PAWN; pt <= KING; ++pt) {
        if (atk & pos.pieces(by, static_cast<PieceType>(pt))) {
            return PIECE_VAL[pt];
        }
    }
    return 0;
}

bool has_any_legal_move(const Position& pos) {
    MoveList list;
    movegen::generate_legal(pos, list);
    return list.count > 0;
}

bool has_mate_in_one(Position& pos) {
    MoveList list;
    movegen::generate_legal(pos, list);
    for (int i = 0; i < list.count; ++i) {
        Move m = list.moves[i];
        if (!pos.gives_check(m)) continue;
        pos.make_move(m);
        bool mated = pos.in_check() && !has_any_legal_move(pos);
        pos.unmake_move();
        if (mated) return true;
    }
    return false;
}

void push_unique_tag(std::vector<std::string>& tags, const char* tag) {
    for (const auto& existing : tags) {
        if (existing == tag) return;
    }
    tags.emplace_back(tag);
}

bool has_tag(const std::vector<std::string>& tags, const char* tag) {
    for (const auto& existing : tags) {
        if (existing == tag) return true;
    }
    return false;
}

void push_unique_square(std::vector<std::string>& squares, Square sq) {
    if (sq == SQ_NONE || static_cast<int>(squares.size()) >= EXPLAIN_FACTS_MAX_KEY_SQUARES) {
        return;
    }
    std::string s = square_to_str(sq);
    for (const auto& existing : squares) {
        if (existing == s) return;
    }
    squares.push_back(std::move(s));
}

int material_balance_cp(const Position& pos, Color us) {
    Color them = ~us;
    int score = 0;
    for (int pt = PAWN; pt <= QUEEN; ++pt) {
        auto type = static_cast<PieceType>(pt);
        score += (bb::popcount(pos.pieces(us, type)) - bb::popcount(pos.pieces(them, type))) * PIECE_VAL[pt];
    }
    return score;
}

int game_phase(const Position& pos) {
    int phase = 0;
    for (int pt = KNIGHT; pt <= QUEEN; ++pt) {
        phase += bb::popcount(pos.pieces(static_cast<PieceType>(pt))) * PHASE_WEIGHT[pt];
    }
    return phase;
}

int min_center_dist(Square sq) {
    int d = bb::chebyshev_dist(sq, SQ_D4);
    d = std::min(d, bb::chebyshev_dist(sq, SQ_E4));
    d = std::min(d, bb::chebyshev_dist(sq, SQ_D5));
    d = std::min(d, bb::chebyshev_dist(sq, SQ_E5));
    return d;
}

int king_danger_score(const Position& pos, Color c) {
    Color them = ~c;
    Square ksq = pos.king_sq(c);
    Bitboard ring = bb::KING_RING[c][ksq];
    Bitboard occ = pos.pieces();
    int danger = 0;

    Bitboard ep = pos.pieces(them, PAWN);
    while (ep) {
        Square s = bb::pop_lsb(ep);
        if (bb::PAWN_ATTACKS[them][s] & ring) danger += 1;
    }
    Bitboard en = pos.pieces(them, KNIGHT);
    while (en) {
        Square s = bb::pop_lsb(en);
        if (bb::KNIGHT_ATTACKS[s] & ring) danger += 2;
    }
    Bitboard eb = pos.pieces(them, BISHOP);
    while (eb) {
        Square s = bb::pop_lsb(eb);
        if (bb::bishop_attacks(s, occ) & ring) danger += 2;
    }
    Bitboard er = pos.pieces(them, ROOK);
    while (er) {
        Square s = bb::pop_lsb(er);
        if (bb::rook_attacks(s, occ) & ring) danger += 3;
    }
    Bitboard eq = pos.pieces(them, QUEEN);
    while (eq) {
        Square s = bb::pop_lsb(eq);
        if (bb::queen_attacks(s, occ) & ring) danger += 4;
    }

    // Center king penalty when queens remain on the board.
    if (pos.pieces(QUEEN)) {
        int rr = relative_rank(c, ksq);
        int f = file_of(ksq);
        if (rr == 0 && (f == 3 || f == 4)) {
            danger += 2;
        }
    }

    // Pawn shield bonus reduces danger.
    int kr = rank_of(ksq);
    int kf = file_of(ksq);
    int sr = (c == WHITE) ? (kr + 1) : (kr - 1);
    if (sr >= 0 && sr <= 7) {
        Bitboard our_pawns = pos.pieces(c, PAWN);
        for (int df = -1; df <= 1; ++df) {
            int nf = kf + df;
            if (nf >= 0 && nf <= 7) {
                if (our_pawns & bb::square_bb(make_square(nf, sr))) {
                    danger -= 1;
                }
            }
        }
    }

    return danger;
}

int central_control_score(const Position& pos, Color c) {
    Bitboard occ = pos.pieces();
    int score = 0;

    // Occupancy of core center squares.
    score += bb::popcount(pos.pieces(c, PAWN) & CENTER_BB) * 2;
    score += bb::popcount((pos.pieces(c) & ~pos.pieces(c, PAWN) & ~pos.pieces(c, KING)) & CENTER_BB);

    // Distinct core center squares attacked.
    Bitboard attacked = 0;
    attacked |= bb::pawn_attacks_bb(c, pos.pieces(c, PAWN));
    Bitboard n = pos.pieces(c, KNIGHT);
    while (n) attacked |= bb::KNIGHT_ATTACKS[bb::pop_lsb(n)];
    Bitboard b = pos.pieces(c, BISHOP);
    while (b) attacked |= bb::bishop_attacks(bb::pop_lsb(b), occ);
    Bitboard r = pos.pieces(c, ROOK);
    while (r) attacked |= bb::rook_attacks(bb::pop_lsb(r), occ);
    Bitboard q = pos.pieces(c, QUEEN);
    while (q) attacked |= bb::queen_attacks(bb::pop_lsb(q), occ);

    score += bb::popcount(attacked & CENTER_BB);
    return score;
}

struct RayMotif {
    Square slider_sq;
    Square front_sq;
    Square back_sq;

    bool operator==(const RayMotif& o) const {
        return slider_sq == o.slider_sq && front_sq == o.front_sq && back_sq == o.back_sq;
    }
};

void collect_pins_and_skewers(const Position& pos, Color us,
                              std::vector<RayMotif>& pins,
                              std::vector<RayMotif>& skewers) {
    Color them = ~us;
    Bitboard occ = pos.pieces();
    Bitboard enemy = pos.pieces(them);
    Bitboard sliders = pos.pieces(us, BISHOP, ROOK) | pos.pieces(us, QUEEN);

    while (sliders) {
        Square s = bb::pop_lsb(sliders);
        PieceType s_pt = piece_type(pos.piece_on(s));
        Bitboard direct = slider_attacks_for(s_pt, s, occ);
        Bitboard first_hits = direct & enemy;

        while (first_hits) {
            Square f_sq = bb::pop_lsb(first_hits);
            Bitboard occ_no_f = occ ^ bb::square_bb(f_sq);
            Bitboard behind_bb = slider_attacks_for(s_pt, s, occ_no_f) & ~direct & bb::LINE_BB[s][f_sq] & occ;
            if (!behind_bb) continue;

            // Pick the closest blocker behind f_sq along the ray (only one can be uncovered).
            Square b_sq = bb::lsb(behind_bb);
            Piece bp = pos.piece_on(b_sq);
            if (bp == NO_PIECE || piece_color(bp) != them) continue;

            PieceType f_pt = piece_type(pos.piece_on(f_sq));
            PieceType b_pt = piece_type(bp);

            bool is_pin = (f_pt != KING) &&
                          ((b_pt == KING) ||
                           (b_pt == QUEEN && f_pt != QUEEN) ||
                           (f_pt != PAWN && PIECE_VAL[b_pt] > PIECE_VAL[f_pt] && PIECE_VAL[b_pt] >= PIECE_VAL[ROOK]));
            if (is_pin) {
                pins.push_back(RayMotif{s, f_sq, b_sq});
            }

            bool is_skewer = (b_pt != PAWN) &&
                             (PIECE_VAL[f_pt] > PIECE_VAL[b_pt]) &&
                             (f_pt == KING || PIECE_VAL[f_pt] >= PIECE_VAL[ROOK]);
            if (is_skewer) {
                skewers.push_back(RayMotif{s, f_sq, b_sq});
            }
        }
    }
}

bool contains_motif(const std::vector<RayMotif>& list, const RayMotif& m) {
    for (const auto& item : list) {
        if (item == m) return true;
    }
    return false;
}

int score_to_normalized_cp(int score) {
    if (score >= SCORE_MATE_IN_MAX_PLY) return MATE_MARGIN_CAP;
    if (score <= SCORE_MATED_IN_MAX_PLY) return -MATE_MARGIN_CAP;
    return score;
}

std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 4);
    for (unsigned char ch : input) {
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
                    out += buf;
                } else if (ch >= 0x80) {
                    // Enforce plain ASCII output.
                    out.push_back('-');
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string describe_tag(const std::string& tag, const ExplainFacts& facts) {
    if (tag == "check") return "gives check";
    if (tag == "checkmate_threat") return "threatens checkmate";
    if (tag == "sacrifice") return "sacrifices material for a strong position";
    if (tag == "capture_win") return "wins material";
    if (tag == "fork") {
        if (facts.key_squares.size() >= 4) {
            return "forks targets on " + facts.key_squares[2] + " and " + facts.key_squares[3];
        }
        return "forks multiple targets";
    }
    if (tag == "pin") return "creates a pin";
    if (tag == "skewer") return "creates a skewer";
    if (tag == "discovered_attack") return "uncovers a discovered attack";
    if (tag == "promotion") return "promotes a pawn";
    if (tag == "defends_threat") return "defends an opponent threat";
    if (tag == "castling") return "castles for king safety";
    if (tag == "king_safety_improve") return "improves king safety";
    if (tag == "passed_pawn_push") return "advances a passed pawn";
    if (tag == "rook_open_file") return "takes an open file";
    if (tag == "rook_7th_rank") return "invades the seventh rank";
    if (tag == "bishop_pair") return "secures the bishop pair";
    if (tag == "central_control") return "boosts central control";
    if (tag == "endgame_king_activity") return "activates the king in the endgame";
    if (tag == "simplification_ahead") return "simplifies while ahead";
    return "improves the position";
}

std::string build_plain_template(const ExplainFacts& facts) {
    if (has_tag(facts.tactical_tags, "checkmate")) {
        return facts.move_san + " delivers checkmate.";
    }

    std::vector<std::string> phrases;
    auto maybe_add = [&](const std::string& tag) {
        if (phrases.size() >= 2) return;
        // Avoid redundant "castles for king safety and improves king safety".
        if (tag == "king_safety_improve" && has_tag(facts.positional_tags, "castling")) return;
        phrases.push_back(describe_tag(tag, facts));
    };

    // Prioritize high-signal tactical tags first, then positional tags.
    static constexpr const char* TAC_ORDER[] = {
        "check", "checkmate_threat", "promotion", "sacrifice", "fork",
        "discovered_attack", "pin", "skewer", "defends_threat", "capture_win"
    };
    for (const char* tag : TAC_ORDER) {
        if (has_tag(facts.tactical_tags, tag)) maybe_add(tag);
    }
    for (const auto& tag : facts.positional_tags) {
        maybe_add(tag);
    }

    std::string sentence = facts.move_san;
    if (phrases.empty()) {
        sentence += " is the selected move";
    } else if (phrases.size() == 1) {
        sentence += " " + phrases[0];
    } else {
        sentence += " " + phrases[0] + " and " + phrases[1];
    }

    if (facts.mate_in.has_value() && *facts.mate_in > 0) {
        sentence += " (mate in " + std::to_string(*facts.mate_in) + ")";
    } else if (facts.runner_up.has_value()) {
        const auto& ru = *facts.runner_up;
        if (ru.margin_cp >= 0) {
            sentence += " (+" + std::to_string(ru.margin_cp) + " cp over " + ru.move_san + ")";
        } else {
            sentence += " (" + std::to_string(ru.margin_cp) + " cp vs " + ru.move_san + ")";
        }
    }

    sentence.push_back('.');
    return sentence;
}

} // namespace

std::string format_move_san(const Position& pos, Move m) {
    if (m == MOVE_NONE) return "0000";

    MoveFlag flag = move_flag(m);
    Square from = move_from(m);
    Square to = move_to(m);
    Piece moved = pos.piece_on(from);
    if (moved == NO_PIECE || !pos.is_legal(m)) {
        return "0000";
    }

    std::string san;
    if (flag == MF_KING_CASTLE) {
        san = "O-O";
    } else if (flag == MF_QUEEN_CASTLE) {
        san = "O-O-O";
    } else {
        PieceType pt = piece_type(moved);
        if (pt == PAWN) {
            if (is_capture(m)) {
                san.push_back(static_cast<char>('a' + file_of(from)));
                san.push_back('x');
            }
            san += square_to_str(to);
            if (is_promotion(m)) {
                san.push_back('=');
                san.push_back(piece_letter(promo_piece_type(m)));
            }
        } else {
            san.push_back(piece_letter(pt));

            // Standard SAN disambiguation across legal moves.
            MoveList list;
            movegen::generate_legal(pos, list);
            bool need_disambig = false;
            bool same_file = false;
            bool same_rank = false;
            for (int i = 0; i < list.count; ++i) {
                Move other = list.moves[i];
                if (other == m) continue;
                if (move_to(other) != to) continue;
                Square ofrom = move_from(other);
                if (ofrom == from) continue;
                if (piece_type(pos.piece_on(ofrom)) != pt) continue;
                need_disambig = true;
                if (file_of(ofrom) == file_of(from)) same_file = true;
                if (rank_of(ofrom) == rank_of(from)) same_rank = true;
            }
            if (need_disambig) {
                if (!same_file) {
                    san.push_back(static_cast<char>('a' + file_of(from)));
                } else if (!same_rank) {
                    san.push_back(static_cast<char>('1' + rank_of(from)));
                } else {
                    san.push_back(static_cast<char>('a' + file_of(from)));
                    san.push_back(static_cast<char>('1' + rank_of(from)));
                }
            }

            if (is_capture(m)) {
                san.push_back('x');
            }
            san += square_to_str(to);
        }
    }

    Position after = pos;
    after.make_move(m);
    if (after.in_check()) {
        san.push_back(has_any_legal_move(after) ? '+' : '#');
    }
    return san;
}

ExplainFacts extract_explain_facts(const Position& pos, const ExplainContext& ctx) {
    ExplainFacts facts;
    facts.version = EXPLAIN_FACTS_SCHEMA_VERSION;
    facts.wdl = ctx.wdl;

    if (ctx.policy_prob.has_value() && std::isfinite(*ctx.policy_prob)) {
        facts.policy_prob = std::clamp(*ctx.policy_prob, 0.0, 1.0);
    }

    // Populate score / mate fields from caller context first.
    if (ctx.score >= SCORE_MATE_IN_MAX_PLY) {
        int plies = SCORE_MATE - ctx.score;
        facts.mate_in = std::max(1, (plies + 1) / 2);
    } else if (ctx.score <= SCORE_MATED_IN_MAX_PLY) {
        int plies = SCORE_MATE + ctx.score;
        facts.mate_in = -std::max(1, (plies + 1) / 2);
    } else {
        facts.score_cp = ctx.score;
    }

    Move m = ctx.best_move;
    if (m == MOVE_NONE || !pos.is_legal(m)) {
        facts.plain_template = "No legal move available.";
        return facts;
    }

    Color us = pos.side_to_move();
    Color them = ~us;
    Square from = move_from(m);
    Square to = move_to(m);
    Piece moved_piece = pos.piece_on(from);
    PieceType moved_pt = piece_type(moved_piece);
    PieceType after_pt = is_promotion(m) ? promo_piece_type(m) : moved_pt;
    Piece captured_piece = is_ep(m) ? make_piece(them, PAWN) : pos.piece_on(to);
    PieceType captured_pt = (captured_piece == NO_PIECE) ? NO_PIECE_TYPE : piece_type(captured_piece);

    facts.move_uci = move_to_uci(m);
    facts.move_san = format_move_san(pos, m);

    push_unique_square(facts.key_squares, from);
    push_unique_square(facts.key_squares, to);

    // Build verified PV SAN (up to 6 plies, zero illegal moves).
    facts.pv_san.push_back(facts.move_san);
    if (!ctx.pv.empty() && ctx.pv[0] == m) {
        Position pv_pos = pos;
        pv_pos.make_move(m);
        int limit = std::min(static_cast<int>(ctx.pv.size()), EXPLAIN_FACTS_MAX_PV_PLIES);
        for (int i = 1; i < limit; ++i) {
            Move pm = ctx.pv[i];
            if (pm == MOVE_NONE || !pv_pos.is_legal(pm)) break;
            facts.pv_san.push_back(format_move_san(pv_pos, pm));
            pv_pos.make_move(pm);
        }
    }

    // Runner-up comparison.
    if (ctx.runner_up_move != MOVE_NONE &&
        ctx.runner_up_move != m &&
        pos.is_legal(ctx.runner_up_move)) {
        ExplainRunnerUp ru;
        ru.move_san = format_move_san(pos, ctx.runner_up_move);
        if (ctx.runner_up_score != SCORE_NONE) {
            ru.margin_cp = score_to_normalized_cp(ctx.score) - score_to_normalized_cp(ctx.runner_up_score);
        }
        facts.runner_up = std::move(ru);
    }

    Position after = pos;
    after.make_move(m);

    // ---- Tactical Tags (11) ----
    bool is_check = after.in_check();
    bool is_checkmate = is_check && !has_any_legal_move(after);

    if (is_check) {
        push_unique_tag(facts.tactical_tags, "check");
        push_unique_square(facts.key_squares, after.king_sq(them));
    }
    if (is_checkmate) {
        push_unique_tag(facts.tactical_tags, "checkmate");
        facts.mate_in = 1;
        facts.score_cp.reset();
    }

    // checkmate_threat
    if (!is_checkmate) {
        bool mate_threat = (ctx.score >= SCORE_MATE_IN_MAX_PLY);
        if (!mate_threat && !is_check) {
            Position null_after = after;
            null_after.make_null_move();
            mate_threat = has_mate_in_one(null_after);
        }
        if (mate_threat) {
            push_unique_tag(facts.tactical_tags, "checkmate_threat");
        }
    }

    // capture_win and sacrifice
    bool is_winning_capture = is_capture(m) && pos.see_ge(m, 1);
    if (is_winning_capture) {
        push_unique_tag(facts.tactical_tags, "capture_win");
    }

    if (!is_checkmate) {
        bool is_sac = false;
        if (is_capture(m) && !pos.see_ge(m, 0) && ctx.score >= 0) {
            is_sac = true;
        } else if (!is_capture(m) && !is_promotion(m) && moved_pt >= KNIGHT && moved_pt != KING && ctx.score >= 0) {
            MoveList replies;
            movegen::generate_legal(after, replies);
            for (int i = 0; i < replies.count; ++i) {
                Move rm = replies.moves[i];
                if (is_capture(rm) && move_to(rm) == to && after.see_ge(rm, 150)) {
                    is_sac = true;
                    break;
                }
            }
        }
        if (is_sac) {
            push_unique_tag(facts.tactical_tags, "sacrifice");
        }
    }

    // fork
    if (after_pt != KING) {
        Bitboard atk = attacks_from(after_pt, us, to, after.pieces()) & after.pieces(them);
        std::vector<Square> targets;
        while (atk) {
            Square tsq = bb::pop_lsb(atk);
            PieceType tpt = piece_type(after.piece_on(tsq));
            bool forkable = false;
            if (tpt == KING) {
                forkable = true;
            } else if (tpt != PAWN) {
                bool undefended = attackers_by(after, tsq, them) == 0;
                bool higher_value = PIECE_VAL[tpt] > PIECE_VAL[after_pt];
                forkable = undefended || higher_value;
            }
            if (forkable) targets.push_back(tsq);
        }

        if (targets.size() >= 2) {
            int enemy_min_atk = min_attacker_value(after, to, them);
            bool defended = attackers_by(after, to, us) != 0;
            bool safe_enough = is_check || enemy_min_atk == 0 || defended || enemy_min_atk >= PIECE_VAL[after_pt];
            if (safe_enough) {
                push_unique_tag(facts.tactical_tags, "fork");
                for (Square tsq : targets) {
                    push_unique_square(facts.key_squares, tsq);
                }
            }
        }
    }

    // pin and skewer (newly created by this move)
    std::vector<RayMotif> pins_before, skewers_before;
    std::vector<RayMotif> pins_after, skewers_after;
    collect_pins_and_skewers(pos, us, pins_before, skewers_before);
    collect_pins_and_skewers(after, us, pins_after, skewers_after);

    for (const auto& pm : pins_after) {
        if (!contains_motif(pins_before, pm)) {
            push_unique_tag(facts.tactical_tags, "pin");
            push_unique_square(facts.key_squares, pm.front_sq);
            push_unique_square(facts.key_squares, pm.back_sq);
            break;
        }
    }
    for (const auto& sm : skewers_after) {
        if (!contains_motif(skewers_before, sm)) {
            push_unique_tag(facts.tactical_tags, "skewer");
            push_unique_square(facts.key_squares, sm.front_sq);
            push_unique_square(facts.key_squares, sm.back_sq);
            break;
        }
    }

    // discovered_attack
    {
        Bitboard occ_before = pos.pieces();
        Bitboard occ_after = after.pieces();
        Bitboard sliders = (pos.pieces(us, BISHOP, ROOK) | pos.pieces(us, QUEEN)) & ~bb::square_bb(from);
        Square ep_cap_sq = is_ep(m)
            ? static_cast<Square>(us == WHITE ? (to - 8) : (to + 8))
            : SQ_NONE;

        bool found_disc = false;
        while (sliders && !found_disc) {
            Square s = bb::pop_lsb(sliders);
            PieceType s_pt = piece_type(pos.piece_on(s));
            Bitboard newly = slider_attacks_for(s_pt, s, occ_after) &
                             ~slider_attacks_for(s_pt, s, occ_before) &
                             after.pieces(them);
            while (newly) {
                Square tsq = bb::pop_lsb(newly);
                Bitboard between = bb::BETWEEN_BB[s][tsq];
                bool vacated_ray = (between & bb::square_bb(from)) != 0 ||
                                   (ep_cap_sq != SQ_NONE && (between & bb::square_bb(ep_cap_sq)) != 0);
                if (!vacated_ray) continue;

                PieceType tpt = piece_type(after.piece_on(tsq));
                bool meaningful = (tpt == KING) ||
                                  (tpt != PAWN && (attackers_by(after, tsq, them) == 0 ||
                                                   PIECE_VAL[tpt] > PIECE_VAL[s_pt]));
                if (meaningful) {
                    push_unique_tag(facts.tactical_tags, "discovered_attack");
                    push_unique_square(facts.key_squares, s);
                    push_unique_square(facts.key_squares, tsq);
                    found_disc = true;
                    break;
                }
            }
        }
    }

    // promotion
    if (is_promotion(m)) {
        push_unique_tag(facts.tactical_tags, "promotion");
    }

    // defends_threat (stops opponent mate-in-1 or winning capture threat >= 150 cp)
    if (!pos.in_check()) {
        Position null_before = pos;
        null_before.make_null_move();

        bool had_mate_threat = has_mate_in_one(null_before);
        bool defended = false;
        Square defended_sq = SQ_NONE;

        if (had_mate_threat && !has_mate_in_one(after)) {
            defended = true;
            defended_sq = after.king_sq(us);
        }

        if (!defended) {
            MoveList threats;
            movegen::generate_legal(null_before, threats);
            Bitboard threat_squares = 0;
            for (int i = 0; i < threats.count; ++i) {
                Move tm = threats.moves[i];
                if (!is_capture(tm)) continue;
                if (null_before.see_ge(tm, THREAT_SEE_THRESHOLD_CP)) {
                    threat_squares |= bb::square_bb(move_to(tm));
                }
            }

            if (threat_squares) {
                MoveList after_caps;
                movegen::generate_legal(after, after_caps);

                while (threat_squares) {
                    Square tsq = bb::pop_lsb(threat_squares);
                    Square check_sq = (tsq == from) ? to : tsq;
                    bool still_hanging = false;
                    for (int i = 0; i < after_caps.count; ++i) {
                        Move am = after_caps.moves[i];
                        if (!is_capture(am) || move_to(am) != check_sq) continue;
                        if (after.see_ge(am, THREAT_SEE_THRESHOLD_CP)) {
                            still_hanging = true;
                            break;
                        }
                    }
                    if (!still_hanging) {
                        defended = true;
                        defended_sq = tsq;
                        break;
                    }
                }
            }
        }

        if (defended) {
            push_unique_tag(facts.tactical_tags, "defends_threat");
            push_unique_square(facts.key_squares, defended_sq);
        }
    }

    // ---- Positional Tags (9) ----
    bool castling = is_castle(m);
    if (castling) {
        push_unique_tag(facts.positional_tags, "castling");
    }

    // king_safety_improve
    int danger_before = king_danger_score(pos, us);
    int danger_after = king_danger_score(after, us);
    if (castling || (danger_after < danger_before && (pos.pieces(QUEEN) || danger_before - danger_after >= 2))) {
        push_unique_tag(facts.positional_tags, "king_safety_improve");
    }

    // passed_pawn_push
    if (moved_pt == PAWN) {
        if ((bb::PASSED_MASK[us][to] & after.pieces(them, PAWN)) == 0) {
            push_unique_tag(facts.positional_tags, "passed_pawn_push");
        }
    }

    // rook_open_file and rook_7th_rank
    if (moved_pt == ROOK) {
        if ((bb::FILE_BB[file_of(to)] & after.pieces(PAWN)) == 0) {
            push_unique_tag(facts.positional_tags, "rook_open_file");
        }
        if (relative_rank(us, to) == 6) {
            push_unique_tag(facts.positional_tags, "rook_7th_rank");
        }
    }

    // bishop_pair
    {
        int our_b_before = bb::popcount(pos.pieces(us, BISHOP));
        int opp_b_before = bb::popcount(pos.pieces(them, BISHOP));
        int our_b_after = bb::popcount(after.pieces(us, BISHOP));
        int opp_b_after = bb::popcount(after.pieces(them, BISHOP));
        bool had_pair_before = our_b_before >= 2 && opp_b_before < 2;
        bool has_pair_after = our_b_after >= 2 && opp_b_after < 2;
        Bitboard our_bishops = after.pieces(us, BISHOP);
        bool opp_colors = (our_bishops & bb::LIGHT_SQUARES_BB) && (our_bishops & bb::DARK_SQUARES_BB);
        if ((has_pair_after && !had_pair_before) ||
            (has_pair_after && moved_pt == BISHOP && opp_colors)) {
            push_unique_tag(facts.positional_tags, "bishop_pair");
        }
    }

    // central_control
    {
        bool occupies_center = (bb::square_bb(to) & CENTER_BB) != 0;
        int cc_before = central_control_score(pos, us);
        int cc_after = central_control_score(after, us);
        if (occupies_center || cc_after > cc_before) {
            push_unique_tag(facts.positional_tags, "central_control");
        }
    }

    // endgame_king_activity
    if (moved_pt == KING && !castling) {
        int phase = game_phase(pos);
        bool is_endgame = !pos.pieces(QUEEN) || phase <= 6;
        if (is_endgame) {
            bool closer_center = min_center_dist(to) < min_center_dist(from);
            bool advances = phase <= 2 && relative_rank(us, to) > relative_rank(us, from);
            if (closer_center || advances) {
                push_unique_tag(facts.positional_tags, "endgame_king_activity");
            }
        }
    }

    // simplification_ahead
    if (is_capture(m) && captured_pt >= KNIGHT && pos.see_ge(m, -50)) {
        int mat_diff = material_balance_cp(pos, us);
        bool ahead = (captured_pt == QUEEN && (mat_diff >= 100 || ctx.score >= 150)) ||
                     mat_diff >= 150 ||
                     ctx.score >= 250;
        if (ahead) {
            push_unique_tag(facts.positional_tags, "simplification_ahead");
        }
    }

    facts.plain_template = build_plain_template(facts);
    return facts;
}

std::string format_explain_facts_json(const ExplainFacts& facts) {
    std::ostringstream oss;
    oss << "{\"version\":" << facts.version;
    oss << ",\"move_uci\":\"" << json_escape(facts.move_uci) << "\"";
    oss << ",\"move_san\":\"" << json_escape(facts.move_san) << "\"";

    oss << ",\"score_cp\":";
    if (facts.score_cp.has_value()) oss << *facts.score_cp;
    else oss << "null";

    oss << ",\"mate_in\":";
    if (facts.mate_in.has_value()) oss << *facts.mate_in;
    else oss << "null";

    if (facts.wdl.has_value()) {
        const auto& w = *facts.wdl;
        oss << ",\"wdl\":[" << w[0] << "," << w[1] << "," << w[2] << "]";
    }

    if (facts.policy_prob.has_value() && std::isfinite(*facts.policy_prob)) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.4f", *facts.policy_prob);
        oss << ",\"policy_prob\":" << buf;
    }

    auto write_str_array = [&](const char* key, const std::vector<std::string>& vals) {
        oss << ",\"" << key << "\":[";
        for (size_t i = 0; i < vals.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "\"" << json_escape(vals[i]) << "\"";
        }
        oss << "]";
    };

    write_str_array("pv_san", facts.pv_san);
    write_str_array("tactical_tags", facts.tactical_tags);
    write_str_array("positional_tags", facts.positional_tags);
    write_str_array("key_squares", facts.key_squares);

    oss << ",\"runner_up\":";
    if (facts.runner_up.has_value()) {
        oss << "{\"move_san\":\"" << json_escape(facts.runner_up->move_san)
            << "\",\"margin_cp\":" << facts.runner_up->margin_cp << "}";
    } else {
        oss << "null";
    }

    oss << ",\"plain_template\":\"" << json_escape(facts.plain_template) << "\"}";
    return oss.str();
}

std::string format_explain_facts_info_line(const ExplainFacts& facts) {
    return "info string EXPLAIN_FACTS " + format_explain_facts_json(facts);
}

} // namespace vijo
