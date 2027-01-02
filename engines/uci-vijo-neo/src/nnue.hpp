#pragma once

#include "position.hpp"
#include "types.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <string>

namespace vijo::nnue {

// Supported .vnnue architectures:
//   v1 ("VNNUE01\0"): Perspective HalfKP-768 (768 -> 512)x2 -> 1 SCReLU (789,538 / 789,542 B)
//   v2 ("VNNUE02\0", ver=2): Perspective HalfKP-768 (768 -> 128|256|512)x2 -> B SCReLU (B in 1..8 buckets, 36-byte header)
//   v2-res ("VNNUE02\0", ver=3): Same payload + 40-byte header with flags (FLAG_RESIDUAL = 1u for classical + clamped residual)
//   v3-kb ("VNNUE03\0", ver=3): Mirrored King-Bucketed (K*768 -> 128|256|512)x2 -> B SCReLU (K in 1..8, 48-byte header)
constexpr int INPUT_SIZE       = 768;
constexpr int MAX_KING_BUCKETS = 8;
constexpr int KING_BUCKETS_V3  = 8;
constexpr int MAX_FEATURES     = MAX_KING_BUCKETS * INPUT_SIZE; // 6144
constexpr int MAX_HIDDEN_SIZE  = 512;
constexpr int HIDDEN_SIZE      = 512; // v1 default hidden size
constexpr int HIDDEN_SIZE_V2   = 256; // v2/v3 medium hidden size
constexpr int HIDDEN_SIZE_V3   = 128; // ultra-fast L2-resident residual hidden size
constexpr int MAX_OUT_BUCKETS  = 8;
constexpr int OUT_BUCKETS_V2   = 8;
constexpr int QA               = 255;
constexpr int QB               = 64;
constexpr int EVAL_SCALE       = 400;

constexpr uint32_t FORMAT_VERSION    = 1;
constexpr uint32_t FORMAT_VERSION_V2 = 2;
constexpr uint32_t FORMAT_VERSION_V3 = 3;
constexpr uint32_t FLAG_RESIDUAL      = 1u;
constexpr uint32_t FLAG_WDL_TRAINED   = 2u;
constexpr uint32_t FLAG_WIDE_RESIDUAL = 4u;
constexpr uint32_t FLAG_KNOWN_MASK    = FLAG_RESIDUAL | FLAG_WDL_TRAINED | FLAG_WIDE_RESIDUAL;
constexpr char FORMAT_MAGIC[8]    = {'V', 'N', 'N', 'U', 'E', '0', '1', '\0'};
constexpr char FORMAT_MAGIC_V2[8] = {'V', 'N', 'N', 'U', 'E', '0', '2', '\0'};
constexpr char FORMAT_MAGIC_V3[8] = {'V', 'N', 'N', 'U', 'E', '0', '3', '\0'};

// Residual NNUE runtime guardrails (centipawns)
constexpr int RESIDUAL_SCALE_NUM      = 5;
constexpr int RESIDUAL_SCALE_DEN      = 8;
constexpr int RESIDUAL_CLAMP_CP       = 140;
constexpr int RESIDUAL_LAZY_SKIP_CP   = 500;
constexpr int RESIDUAL_LAZY_MARGIN_CP = 160;

// King-bucketed WDL Residual NNUE v3 guardrails (proven zero-bloat bounds matching v0.17.0)
constexpr int RESIDUAL_V3_SCALE_NUM      = 5;
constexpr int RESIDUAL_V3_SCALE_DEN      = 8;
constexpr int RESIDUAL_V3_CLAMP_CP       = 140;
constexpr int RESIDUAL_V3_LAZY_SKIP_CP   = 500;
constexpr int RESIDUAL_V3_LAZY_MARGIN_CP = 160;

// Wide-clamp Residual NNUE v3 guardrails (vijo-neo-v6-8kb-res, FLAG_WIDE_RESIDUAL or H >= 512)
// Trained 1:1 against exact classical eval with +-500 cp authority for endgames and fortresses.
constexpr int RESIDUAL_WIDE_SCALE_NUM      = 1;
constexpr int RESIDUAL_WIDE_SCALE_DEN      = 1;
constexpr int RESIDUAL_WIDE_CLAMP_CP       = 500;
constexpr int RESIDUAL_WIDE_LAZY_SKIP_CP   = 1200;
constexpr int RESIDUAL_WIDE_LAZY_MARGIN_CP = 520;

inline int scale_clamp_residual(int raw_res, int halfmove_clock) {
    int res = (raw_res * RESIDUAL_SCALE_NUM) / RESIDUAL_SCALE_DEN;
    res = std::clamp(res, -RESIDUAL_CLAMP_CP, RESIDUAL_CLAMP_CP);
    if (halfmove_clock > 20) {
        res = (res * (200 - std::min(halfmove_clock, 100))) / 180;
    }
    return res;
}

inline int scale_clamp_residual_kb(int raw_res, int halfmove_clock) {
    int res = (raw_res * RESIDUAL_V3_SCALE_NUM) / RESIDUAL_V3_SCALE_DEN;
    res = std::clamp(res, -RESIDUAL_V3_CLAMP_CP, RESIDUAL_V3_CLAMP_CP);
    if (halfmove_clock > 20) {
        res = (res * (200 - std::min(halfmove_clock, 100))) / 180;
    }
    return res;
}

inline int scale_clamp_residual_wide(int raw_res, int halfmove_clock) {
    int res = (raw_res * RESIDUAL_WIDE_SCALE_NUM) / RESIDUAL_WIDE_SCALE_DEN;
    res = std::clamp(res, -RESIDUAL_WIDE_CLAMP_CP, RESIDUAL_WIDE_CLAMP_CP);
    if (halfmove_clock > 20) {
        res = (res * (200 - std::min(halfmove_clock, 100))) / 180;
    }
    return res;
}

constexpr size_t PAYLOAD_BYTES =
    static_cast<size_t>(INPUT_SIZE) * HIDDEN_SIZE * sizeof(int16_t) + // 786,432
    static_cast<size_t>(HIDDEN_SIZE) * sizeof(int16_t) +              //   1,024
    static_cast<size_t>(2) * HIDDEN_SIZE * sizeof(int16_t) +          //   2,048
    sizeof(int16_t);                                                  //       2

// v1 accepts 32B/36B header; v2 uses 36B/40B header; v3 king-bucketed uses 48B header.
constexpr size_t HEADER_BYTES_32  = 32;
constexpr size_t HEADER_BYTES_36  = 36;
constexpr size_t HEADER_BYTES_40  = 40;
constexpr size_t HEADER_BYTES_48  = 48;
constexpr size_t FILE_BYTES_V1_32 = HEADER_BYTES_32 + PAYLOAD_BYTES; // 789,538
constexpr size_t FILE_BYTES_V1_36 = HEADER_BYTES_36 + PAYLOAD_BYTES; // 789,542

constexpr size_t payload_bytes_v2(int hidden_size, int out_buckets) {
    return (static_cast<size_t>(INPUT_SIZE) * static_cast<size_t>(hidden_size) +
            static_cast<size_t>(hidden_size) +
            static_cast<size_t>(out_buckets) * 2ULL * static_cast<size_t>(hidden_size) +
            static_cast<size_t>(out_buckets)) * sizeof(int16_t);
}

constexpr size_t payload_bytes_v3(int king_buckets, int hidden_size, int out_buckets) {
    return (static_cast<size_t>(king_buckets) * static_cast<size_t>(INPUT_SIZE) * static_cast<size_t>(hidden_size) +
            static_cast<size_t>(hidden_size) +
            static_cast<size_t>(out_buckets) * 2ULL * static_cast<size_t>(hidden_size) +
            static_cast<size_t>(out_buckets)) * sizeof(int16_t);
}

constexpr size_t FILE_BYTES_V2_128_8 = HEADER_BYTES_36 + payload_bytes_v2(HIDDEN_SIZE_V3, OUT_BUCKETS_V2); // 201,012
constexpr size_t FILE_BYTES_V3_128_8 = HEADER_BYTES_40 + payload_bytes_v2(HIDDEN_SIZE_V3, OUT_BUCKETS_V2); // 201,016
constexpr size_t FILE_BYTES_V2_256_8 = HEADER_BYTES_36 + payload_bytes_v2(HIDDEN_SIZE_V2, OUT_BUCKETS_V2); // 401,972
constexpr size_t FILE_BYTES_V3_256_8 = HEADER_BYTES_40 + payload_bytes_v2(HIDDEN_SIZE_V2, OUT_BUCKETS_V2); // 401,976
constexpr size_t FILE_BYTES_V3_KB4_256_8 = HEADER_BYTES_48 + payload_bytes_v3(4, HIDDEN_SIZE_V2, OUT_BUCKETS_V2); // 1,581,632
constexpr size_t FILE_BYTES_V3_KB8_256_8 = HEADER_BYTES_48 + payload_bytes_v3(8, HIDDEN_SIZE_V2, OUT_BUCKETS_V2); // 3,154,496
constexpr size_t FILE_BYTES_V3_KB8_512_8 = HEADER_BYTES_48 + payload_bytes_v3(8, HIDDEN_SIZE, OUT_BUCKETS_V2);    // 6,308,928

// Piece-count output bucket index in [0..num_buckets-1]
inline int output_bucket(int piece_count, int num_buckets) {
    if (num_buckets <= 1) return 0;
    int div = (32 + num_buckets - 1) / num_buckets; // 4 for 8 buckets
    int b = (std::max(piece_count, 2) - 2) / div;
    return std::clamp(b, 0, num_buckets - 1);
}

// Horizontal mirroring mask (0 or 7) for perspective persp given its king square ksq.
inline int king_mirror_mask(Color persp, Square ksq, bool mirrored) {
    if (!mirrored) return 0;
    int rel_ksq = (persp == WHITE) ? static_cast<int>(ksq) : (static_cast<int>(ksq) ^ 56);
    return ((rel_ksq & 7) >= 4) ? 7 : 0;
}

// Mirrored king-bucket index in [0..num_king_buckets-1]:
//   When num_king_buckets == 8:
//     0: rank == 0 && mfile <= 1 (a1,b1 / g1,h1 castled back-rank corner)
//     1: rank == 0 && mfile >= 2 (c1,d1 / e1,f1 center back-rank / uncastled)
//     2: rank == 1 && mfile <= 1 (a2,b2 / g2,h2 lofted/fianchetto castled king)
//     3: rank == 1 && mfile >= 2 (c2,d2 / e2,f2 2nd rank center king)
//     4: rank == 2 && mfile <= 1 (a3,b3 / g3,h3)
//     5: rank == 2 && mfile >= 2 (c3,d3 / e3,f3)
//     6: rank == 3               (a4..d4 / e4..h4 active rank 4 king)
//     7: rank >= 4               (a5..d8 deep active endgame king)
//   When num_king_buckets == 4 (preserved verbatim for v5-kb-res):
//     0: rank <= 1 && mfile <= 1
//     1: rank <= 1 && mfile >= 2
//     2: rank 2..3
//     3: rank 4..7
inline int king_bucket(Color persp, Square ksq, int num_king_buckets, bool mirrored) {
    if (num_king_buckets <= 1) return 0;
    int rel_ksq = (persp == WHITE) ? static_cast<int>(ksq) : (static_cast<int>(ksq) ^ 56);
    int m_mask = mirrored ? (((rel_ksq & 7) >= 4) ? 7 : 0) : 0;
    int m_ksq = rel_ksq ^ m_mask;
    int f = m_ksq & 7;
    int r = m_ksq >> 3;
    if (num_king_buckets == 8) {
        if (r == 0) return (f <= 1) ? 0 : 1;
        if (r == 1) return (f <= 1) ? 2 : 3;
        if (r == 2) return (f <= 1) ? 4 : 5;
        if (r == 3) return 6;
        return 7;
    }
    int b;
    if (r <= 1) {
        b = (f <= 1) ? 0 : 1;
    } else if (r <= 3) {
        b = 2;
    } else {
        b = 3;
    }
    return std::min(b, num_king_buckets - 1);
}

// Perspective feature index in [0..767] (non-king-bucketed v1/v2):
inline int feature_index(Color persp, Piece p, Square sq) {
    int rel_color = (piece_color(p) == persp) ? 0 : 1;
    int pt_idx = static_cast<int>(piece_type(p)) - 1;
    int rel_sq = (persp == WHITE) ? static_cast<int>(sq) : (static_cast<int>(sq) ^ 56);
    return rel_color * 384 + pt_idx * 64 + rel_sq;
}

// King-bucketed + horizontally mirrored perspective feature index in [0..king_buckets*768 - 1]:
inline int feature_index_kb(Color persp, int kb, int mirror_mask, Piece p, Square sq) {
    int rel_color = (piece_color(p) == persp) ? 0 : 1;
    int pt_idx = static_cast<int>(piece_type(p)) - 1;
    int rel_sq = (persp == WHITE) ? static_cast<int>(sq) : (static_cast<int>(sq) ^ 56);
    return kb * INPUT_SIZE + rel_color * 384 + pt_idx * 64 + (rel_sq ^ mirror_mask);
}

struct AlignedI16Deleter {
    void operator()(int16_t* p) const noexcept {
        if (p) ::operator delete[](p, std::align_val_t{32});
    }
};

struct alignas(32) NnueWeights {
    static uint64_t next_weights_id() {
        static std::atomic<uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }

    NnueWeights() : id(next_weights_id()) {}

    void alloc_ft_weights(size_t count) {
        const size_t padded = (count + 15ULL) & ~size_t(15ULL);
        int16_t* p = static_cast<int16_t*>(::operator new[](padded * sizeof(int16_t), std::align_val_t{32}));
        std::fill_n(p, padded, int16_t{0});
        ft_weights.reset(p);
        ft_weights_count = count;
    }

    uint64_t id = 0;
    std::unique_ptr<int16_t[], AlignedI16Deleter> ft_weights;
    size_t ft_weights_count = 0;
    alignas(32) int16_t ft_biases[MAX_HIDDEN_SIZE] = {};
    alignas(32) int16_t out_weights[MAX_OUT_BUCKETS][2][MAX_HIDDEN_SIZE] = {};
    int16_t out_biases[MAX_OUT_BUCKETS] = {};
    int32_t king_buckets = 1;
    bool mirrored = false;
    int32_t hidden_size = HIDDEN_SIZE;
    int32_t out_buckets = 1;
    int32_t eval_scale = EVAL_SCALE;
    uint32_t format_version = FORMAT_VERSION;
    uint32_t flags = 0;
    std::string path;

    bool is_residual() const {
        return (flags & FLAG_RESIDUAL) != 0u;
    }

    bool is_wdl_trained() const {
        return (flags & FLAG_WDL_TRAINED) != 0u;
    }

    bool is_wide_residual() const {
        return is_residual() && (((flags & FLAG_WIDE_RESIDUAL) != 0u) || (hidden_size >= 512));
    }

    bool is_king_bucketed() const {
        return king_buckets > 1 || mirrored;
    }

    const int16_t* ft_row(int feat) const {
        return ft_weights.get() + static_cast<size_t>(feat) * static_cast<size_t>(hidden_size);
    }
};

inline int residual_lazy_skip_cp(const NnueWeights& w) {
    if (w.is_wide_residual()) return RESIDUAL_WIDE_LAZY_SKIP_CP;
    return w.is_king_bucketed() ? RESIDUAL_V3_LAZY_SKIP_CP : RESIDUAL_LAZY_SKIP_CP;
}

inline int residual_lazy_margin_cp(const NnueWeights& w) {
    if (w.is_wide_residual()) return RESIDUAL_WIDE_LAZY_MARGIN_CP;
    return w.is_king_bucketed() ? RESIDUAL_V3_LAZY_MARGIN_CP : RESIDUAL_LAZY_MARGIN_CP;
}

inline int scale_clamp_residual(int raw_res, int halfmove_clock, const NnueWeights& w) {
    if (w.is_wide_residual()) return scale_clamp_residual_wide(raw_res, halfmove_clock);
    return w.is_king_bucketed()
        ? scale_clamp_residual_kb(raw_res, halfmove_clock)
        : scale_clamp_residual(raw_res, halfmove_clock);
}

struct alignas(32) NnueAccumulator {
    alignas(32) int16_t values[COLOR_NB][MAX_HIDDEN_SIZE];
};

struct NnueDelta {
    uint8_t num_add = 0;
    uint8_t num_sub = 0;
    uint16_t add_feat[COLOR_NB][2] = {};
    uint16_t sub_feat[COLOR_NB][2] = {};
};

// Build incremental feature delta from position BEFORE move m is applied.
inline NnueDelta make_delta(const Position& pos, Move m) {
    NnueDelta d{};
    if (m == MOVE_NONE) return d;

    Color us = pos.side_to_move();
    Color them = ~us;
    Square from = move_from(m);
    Square to = move_to(m);
    MoveFlag flag = move_flag(m);
    Piece moved = pos.piece_on(from);

    auto push_add = [&](Piece p, Square sq) {
        uint8_t idx = d.num_add++;
        d.add_feat[WHITE][idx] = static_cast<uint16_t>(feature_index(WHITE, p, sq));
        d.add_feat[BLACK][idx] = static_cast<uint16_t>(feature_index(BLACK, p, sq));
    };
    auto push_sub = [&](Piece p, Square sq) {
        uint8_t idx = d.num_sub++;
        d.sub_feat[WHITE][idx] = static_cast<uint16_t>(feature_index(WHITE, p, sq));
        d.sub_feat[BLACK][idx] = static_cast<uint16_t>(feature_index(BLACK, p, sq));
    };

    if (flag == MF_EP_CAPTURE) {
        Square cap_sq = static_cast<Square>(us == WHITE ? (to - 8) : (to + 8));
        push_sub(moved, from);
        push_sub(make_piece(them, PAWN), cap_sq);
        push_add(moved, to);
    } else if (flag == MF_KING_CASTLE) {
        Square rfrom = (us == WHITE) ? SQ_H1 : SQ_H8;
        Square rto = (us == WHITE) ? SQ_F1 : SQ_F8;
        Piece rook = make_piece(us, ROOK);
        push_sub(moved, from);
        push_sub(rook, rfrom);
        push_add(moved, to);
        push_add(rook, rto);
    } else if (flag == MF_QUEEN_CASTLE) {
        Square rfrom = (us == WHITE) ? SQ_A1 : SQ_A8;
        Square rto = (us == WHITE) ? SQ_D1 : SQ_D8;
        Piece rook = make_piece(us, ROOK);
        push_sub(moved, from);
        push_sub(rook, rfrom);
        push_add(moved, to);
        push_add(rook, rto);
    } else {
        push_sub(moved, from);
        if (is_capture(m)) {
            push_sub(pos.piece_on(to), to);
        }
        if (is_promotion(m)) {
            push_add(make_piece(us, promo_piece_type(m)), to);
        } else {
            push_add(moved, to);
        }
    }
    return d;
}

struct NnueMoveRec {
    Move move = MOVE_NONE;
    uint8_t moved = 0;    // Piece moved (NO_PIECE => null move)
    uint8_t captured = 0; // Captured piece on target square (or NO_PIECE)
};

// Decode a compact 4-byte move record into a feature delta (only called when accumulator is actually materialized).
inline NnueDelta decode_move_rec(const NnueMoveRec& rec) {
    NnueDelta d{};
    Move m = rec.move;
    if (m == MOVE_NONE) return d;

    Piece moved = static_cast<Piece>(rec.moved);
    Color us = piece_color(moved);
    Color them = ~us;
    Square from = move_from(m);
    Square to = move_to(m);
    MoveFlag flag = move_flag(m);

    auto push_add = [&](Piece p, Square sq) {
        uint8_t idx = d.num_add++;
        d.add_feat[WHITE][idx] = static_cast<uint16_t>(feature_index(WHITE, p, sq));
        d.add_feat[BLACK][idx] = static_cast<uint16_t>(feature_index(BLACK, p, sq));
    };
    auto push_sub = [&](Piece p, Square sq) {
        uint8_t idx = d.num_sub++;
        d.sub_feat[WHITE][idx] = static_cast<uint16_t>(feature_index(WHITE, p, sq));
        d.sub_feat[BLACK][idx] = static_cast<uint16_t>(feature_index(BLACK, p, sq));
    };

    if (flag == MF_EP_CAPTURE) {
        Square cap_sq = static_cast<Square>(us == WHITE ? (to - 8) : (to + 8));
        push_sub(moved, from);
        push_sub(make_piece(them, PAWN), cap_sq);
        push_add(moved, to);
    } else if (flag == MF_KING_CASTLE) {
        Square rfrom = (us == WHITE) ? SQ_H1 : SQ_H8;
        Square rto = (us == WHITE) ? SQ_F1 : SQ_F8;
        Piece rook = make_piece(us, ROOK);
        push_sub(moved, from);
        push_sub(rook, rfrom);
        push_add(moved, to);
        push_add(rook, rto);
    } else if (flag == MF_QUEEN_CASTLE) {
        Square rfrom = (us == WHITE) ? SQ_A1 : SQ_A8;
        Square rto = (us == WHITE) ? SQ_D1 : SQ_D8;
        Piece rook = make_piece(us, ROOK);
        push_sub(moved, from);
        push_sub(rook, rfrom);
        push_add(moved, to);
        push_add(rook, rto);
    } else {
        push_sub(moved, from);
        if (is_capture(m)) {
            push_sub(static_cast<Piece>(rec.captured), to);
        }
        if (is_promotion(m)) {
            push_add(make_piece(us, promo_piece_type(m)), to);
        } else {
            push_add(moved, to);
        }
    }
    return d;
}

struct PerspDelta {
    uint8_t num_add = 0;
    uint8_t num_sub = 0;
    uint16_t add_feat[2] = {};
    uint16_t sub_feat[2] = {};
};

// Decode a compact 4-byte move record into a single-perspective king-bucketed feature delta.
inline PerspDelta decode_move_rec_persp(const NnueMoveRec& rec, Color persp, int kb, int mirror_mask) {
    PerspDelta d{};
    Move m = rec.move;
    if (m == MOVE_NONE) return d;

    Piece moved = static_cast<Piece>(rec.moved);
    Color us = piece_color(moved);
    Color them = ~us;
    Square from = move_from(m);
    Square to = move_to(m);
    MoveFlag flag = move_flag(m);

    auto push_add = [&](Piece p, Square sq) {
        d.add_feat[d.num_add++] = static_cast<uint16_t>(feature_index_kb(persp, kb, mirror_mask, p, sq));
    };
    auto push_sub = [&](Piece p, Square sq) {
        d.sub_feat[d.num_sub++] = static_cast<uint16_t>(feature_index_kb(persp, kb, mirror_mask, p, sq));
    };

    if (flag == MF_EP_CAPTURE) {
        Square cap_sq = static_cast<Square>(us == WHITE ? (to - 8) : (to + 8));
        push_sub(moved, from);
        push_sub(make_piece(them, PAWN), cap_sq);
        push_add(moved, to);
    } else if (flag == MF_KING_CASTLE) {
        Square rfrom = (us == WHITE) ? SQ_H1 : SQ_H8;
        Square rto = (us == WHITE) ? SQ_F1 : SQ_F8;
        Piece rook = make_piece(us, ROOK);
        push_sub(moved, from);
        push_sub(rook, rfrom);
        push_add(moved, to);
        push_add(rook, rto);
    } else if (flag == MF_QUEEN_CASTLE) {
        Square rfrom = (us == WHITE) ? SQ_A1 : SQ_A8;
        Square rto = (us == WHITE) ? SQ_D1 : SQ_D8;
        Piece rook = make_piece(us, ROOK);
        push_sub(moved, from);
        push_sub(rook, rfrom);
        push_add(moved, to);
        push_add(rook, rto);
    } else {
        push_sub(moved, from);
        if (is_capture(m)) {
            push_sub(static_cast<Piece>(rec.captured), to);
        }
        if (is_promotion(m)) {
            push_add(make_piece(us, promo_piece_type(m)), to);
        } else {
            push_add(moved, to);
        }
    }
    return d;
}

class alignas(32) NnueAccStack {
public:
    static constexpr int STACK_SIZE = MAX_PLY + 8;

    void reset(const NnueWeights& weights, const Position& root_pos);
    void invalidate_finny();

    // Ultra-fast deferred 4-byte push (zero feature_index math or accumulator cacheline writes on skipped nodes)
    inline void push_move(int next_ply, Move m, Piece moved, Piece captured) {
        if (next_ply > 0 && next_ply < STACK_SIZE) {
            recs_[next_ply].move = m;
            recs_[next_ply].moved = static_cast<uint8_t>(moved);
            recs_[next_ply].captured = static_cast<uint8_t>(captured);
            ksq_[next_ply][WHITE] = ksq_[next_ply - 1][WHITE];
            ksq_[next_ply][BLACK] = ksq_[next_ply - 1][BLACK];
            if (piece_type(moved) == KING) {
                ksq_[next_ply][piece_color(moved)] = static_cast<uint8_t>(move_to(m));
            }
            has_delta_[next_ply] = 0;
            computed_[next_ply][WHITE] = 0;
            computed_[next_ply][BLACK] = 0;
        }
    }

    inline void push_delta(int next_ply, const NnueDelta& delta) {
        if (next_ply > 0 && next_ply < STACK_SIZE) {
            deltas_[next_ply] = delta;
            ksq_[next_ply][WHITE] = ksq_[next_ply - 1][WHITE];
            ksq_[next_ply][BLACK] = ksq_[next_ply - 1][BLACK];
            has_delta_[next_ply] = 1;
            computed_[next_ply][WHITE] = 0;
            computed_[next_ply][BLACK] = 0;
        }
    }

    inline void push_null(int next_ply) {
        if (next_ply > 0 && next_ply < STACK_SIZE) {
            recs_[next_ply].move = MOVE_NONE;
            recs_[next_ply].moved = 0;
            recs_[next_ply].captured = 0;
            ksq_[next_ply][WHITE] = ksq_[next_ply - 1][WHITE];
            ksq_[next_ply][BLACK] = ksq_[next_ply - 1][BLACK];
            has_delta_[next_ply] = 0;
            computed_[next_ply][WHITE] = 0;
            computed_[next_ply][BLACK] = 0;
        }
    }

    // Materialize ply accumulator (packed 2*H stride + per-perspective king-bucket refresh + zero-copy null moves) and evaluate directly.
    int evaluate_ply(const NnueWeights& weights, const Position& pos, int ply);

    // Materialize ply accumulator and copy into a caller-visible NnueAccumulator (for parity/debug checks).
    void materialize_to(const NnueWeights& weights, const Position& pos, int ply, NnueAccumulator& out);

    // Return pointer pair (white, black) of length weights.hidden_size.
    void ensure_computed_ptrs(const NnueWeights& weights, const Position& pos, int ply,
                              const int16_t*& out_w, const int16_t*& out_b);

private:
    struct alignas(32) FinnyEntry {
        Bitboard by_color[COLOR_NB] = {};
        Bitboard by_type[PIECE_TYPE_NB] = {};
        alignas(32) int16_t acc[MAX_HIDDEN_SIZE] = {};
        bool valid = false;
    };

    inline int16_t* slot_ptr(int slot, Color c) {
        return acc_data_ + (static_cast<size_t>(slot) * COLOR_NB + static_cast<size_t>(c)) * static_cast<size_t>(stride_);
    }

    void refresh_persp_finny(const NnueWeights& weights, const Position& pos,
                             Color persp, int kb, int mir, int16_t* dst);

    // Hot compact metadata arrays (L1-resident: ~2.6 KB total)
    NnueMoveRec recs_[STACK_SIZE] = {};
    uint8_t ksq_[STACK_SIZE][COLOR_NB] = {};
    uint8_t computed_[STACK_SIZE][COLOR_NB] = {};
    uint8_t has_delta_[STACK_SIZE] = {};
    uint8_t slot_[STACK_SIZE][COLOR_NB] = {};
    int32_t stride_ = HIDDEN_SIZE_V2;
    uint64_t finny_weights_id_ = 0;

    // Cold explicit delta fallback (only used by legacy push_delta)
    NnueDelta deltas_[STACK_SIZE] = {};

    // Compact per-worker Finny Table (~35 KB, L2-resident) for fast king-crossing & root refreshes
    alignas(32) FinnyEntry finny_[COLOR_NB][MAX_KING_BUCKETS][2] = {};

    // Packed accumulator slab: ply p uses [2*p*H .. 2*(p+1)*H)
    alignas(32) int16_t acc_data_[STACK_SIZE * COLOR_NB * MAX_HIDDEN_SIZE];
};

// Load a .vnnue v1 or v2 weight file into an immutable shared_ptr (returns nullptr on error).
std::shared_ptr<const NnueWeights> load_weights(const std::string& path, std::string* error_out = nullptr);

// Probe default weights path relative to the executable and working directory (v2 preferred, v1 fallback).
std::string find_default_eval_file(const std::string& argv0 = "");

// Full accumulator refresh from position.
void refresh(const NnueWeights& weights, const Position& pos, NnueAccumulator& acc);

// Incremental accumulator update from src -> dst using a move delta.
void apply_delta(const NnueWeights& weights, const NnueAccumulator& src, NnueAccumulator& dst, const NnueDelta& delta);

// Convenience: apply move directly using position BEFORE move m.
void apply_move(const NnueWeights& weights, const Position& pos_before, Move m, const NnueAccumulator& src, NnueAccumulator& dst);

// Fast SIMD forward pass (AVX2 -> SSE2 -> scalar fallback, bit-identical to scalar).
int evaluate(const NnueWeights& weights, const NnueAccumulator& acc, Color stm, int piece_count = 32);

// Exact scalar reference forward pass (used for parity verification and fallback).
int evaluate_scalar(const NnueWeights& weights, const NnueAccumulator& acc, Color stm, int piece_count = 32);

// Active SIMD backend label ("AVX2", "SSE2", or "SCALAR").
const char* simd_backend_name();

// Deterministic synthetic .vnnue writer for built-in self-test / parity verification.
bool write_synthetic_vnnue(const std::string& path, bool include_reserved_field = false, uint64_t seed = 0x56494A4F3032ULL);

struct ParityReport {
    bool passed = false;
    int plies_checked = 0;
    int null_moves_checked = 0;
    int max_acc_diff = 0;
    int max_cp_diff = 0;
    std::string backend;
    std::string error;
};

// Run 10,000+ ply parity check across tactical/castling/EP/promotion positions.
ParityReport run_parity_check(const std::shared_ptr<const NnueWeights>& weights_opt, int target_plies = 10000);

} // namespace vijo::nnue
