#include "bitboard.hpp"

#include <algorithm>
#include <cstring>

namespace vijo::bb {

Bitboard FILE_BB[8] = {};
Bitboard RANK_BB[8] = {};
Bitboard ADJACENT_FILES_BB[8] = {};
Bitboard PAWN_ATTACKS[COLOR_NB][SQ_NB] = {};
Bitboard KNIGHT_ATTACKS[SQ_NB] = {};
Bitboard KING_ATTACKS[SQ_NB] = {};
Bitboard BETWEEN_BB[SQ_NB][SQ_NB] = {};
Bitboard LINE_BB[SQ_NB][SQ_NB] = {};
Bitboard PASSED_MASK[COLOR_NB][SQ_NB] = {};
Bitboard FORWARD_FILE_BB[COLOR_NB][SQ_NB] = {};
Bitboard OUTPOST_MASK[COLOR_NB][SQ_NB] = {};
Bitboard KING_RING[COLOR_NB][SQ_NB] = {};

Magic ROOK_MAGICS[SQ_NB] = {};
Magic BISHOP_MAGICS[SQ_NB] = {};

namespace {

Bitboard ROOK_ATTACK_TABLE[102400] = {};
Bitboard BISHOP_ATTACK_TABLE[5248] = {};

constexpr uint64_t ROOK_MAGIC_NUMS[64] = {
    0x6080001020400880ULL, 0x0340400010002000ULL, 0x0280100080a00008ULL, 0x1180080005500081ULL,
    0x4080020800800400ULL, 0x0900080100140022ULL, 0x0180050006000080ULL, 0x0200058402072045ULL,
    0x1008800880400420ULL, 0x0000400020100040ULL, 0x0800801000200080ULL, 0x0008800800801002ULL,
    0x0082000810060020ULL, 0x8052000402001008ULL, 0x8002000200080104ULL, 0x0001000081002042ULL,
    0x0840008000804024ULL, 0x6001010020804000ULL, 0x0488888010002001ULL, 0x0010808010040800ULL,
    0x0020828004000800ULL, 0x048081800e000400ULL, 0x00008400020830c1ULL, 0x0400020000708104ULL,
    0x018000424000201cULL, 0x8840004080200080ULL, 0x0082004200148022ULL, 0x0000080080100080ULL,
    0x0008008080080400ULL, 0xc010040080800200ULL, 0x01010003000c0600ULL, 0xa018288200041141ULL,
    0x403080400280042cULL, 0x0020100020400043ULL, 0x8220002101001042ULL, 0x4010010008080080ULL,
    0x0140800800800400ULL, 0x32c3000209000400ULL, 0x0080800200800100ULL, 0x0010008102000044ULL,
    0x0800802040008000ULL, 0x0d10004020004008ULL, 0x1000100020008080ULL, 0x4200d00061050008ULL,
    0x0084080004008080ULL, 0x4008020004008080ULL, 0x0f00108102040008ULL, 0x12010108884a000cULL,
    0x0080004000802080ULL, 0x1040004020008380ULL, 0x0400802000100080ULL, 0x0380100080080280ULL,
    0x004d080100845100ULL, 0x0805010108040100ULL, 0x1000080110020400ULL, 0x0000004c10810200ULL,
    0xc302018490650142ULL, 0x0002001040210082ULL, 0x8404442000090011ULL, 0x0024210124100059ULL,
    0x0201001800141013ULL, 0x000100040028820dULL, 0x0010100802010084ULL, 0x0000050410402082ULL
};

constexpr uint64_t BISHOP_MAGIC_NUMS[64] = {
    0x01202024004550c0ULL, 0x14100e0a81021000ULL, 0x6042420041000400ULL, 0x6008224140615080ULL,
    0x1508484001001102ULL, 0x0004442004000000ULL, 0x0500424860080310ULL, 0x0800208818111002ULL,
    0x4080200401084100ULL, 0x4204080808008030ULL, 0x9000100410504000ULL, 0xc20204042088b002ULL,
    0x0020020210000020ULL, 0x0004089004211680ULL, 0x1004010088254000ULL, 0x0024010101012011ULL,
    0x2008008428284820ULL, 0x0030d0c430420048ULL, 0x2048000244840081ULL, 0x00a8011402428804ULL,
    0x2106020412022100ULL, 0x0042002822100200ULL, 0x1007008201700200ULL, 0x1810a40184044a00ULL,
    0x1205102040020800ULL, 0xa004200810012100ULL, 0x1004010010880082ULL, 0x0004080004021002ULL,
    0x2800840006020208ULL, 0x0080404022011004ULL, 0x0804013408809002ULL, 0x0008902001010800ULL,
    0x20112020800a4800ULL, 0x1003042300901040ULL, 0x9900243000080080ULL, 0x0c05400822220200ULL,
    0x0002020400060082ULL, 0x0820280840808040ULL, 0x0428810101005800ULL, 0x0202108a00010048ULL,
    0x8401101090000400ULL, 0x8100881852008801ULL, 0x0080802801000814ULL, 0x8000102028008421ULL,
    0x0000400281200a00ULL, 0x4032060161000200ULL, 0x0004080220484400ULL, 0x8008008110410600ULL,
    0x80888a1002204002ULL, 0x0040430808220424ULL, 0x0800320284114300ULL, 0xa612000484040200ULL,
    0x842b804010838001ULL, 0x0100400304010002ULL, 0x8020c404080044c1ULL, 0x8002100401004400ULL,
    0xd122840041442000ULL, 0x00080202210402a4ULL, 0x1600084201092100ULL, 0x0020800021841100ULL,
    0xa0001a4410a20208ULL, 0x82000440d0020080ULL, 0x4000291010049101ULL, 0x0002204400820248ULL
};

Bitboard rook_mask(int sq) {
    int r = sq >> 3, f = sq & 7;
    Bitboard m = 0;
    for (int nr = r + 1; nr <= 6; ++nr) m |= 1ULL << (nr * 8 + f);
    for (int nr = r - 1; nr >= 1; --nr) m |= 1ULL << (nr * 8 + f);
    for (int nf = f + 1; nf <= 6; ++nf) m |= 1ULL << (r * 8 + nf);
    for (int nf = f - 1; nf >= 1; --nf) m |= 1ULL << (r * 8 + nf);
    return m;
}

Bitboard bishop_mask(int sq) {
    int r = sq >> 3, f = sq & 7;
    Bitboard m = 0;
    for (int nr = r + 1, nf = f + 1; nr <= 6 && nf <= 6; ++nr, ++nf) m |= 1ULL << (nr * 8 + nf);
    for (int nr = r + 1, nf = f - 1; nr <= 6 && nf >= 1; ++nr, --nf) m |= 1ULL << (nr * 8 + nf);
    for (int nr = r - 1, nf = f + 1; nr >= 1 && nf <= 6; --nr, ++nf) m |= 1ULL << (nr * 8 + nf);
    for (int nr = r - 1, nf = f - 1; nr >= 1 && nf >= 1; --nr, --nf) m |= 1ULL << (nr * 8 + nf);
    return m;
}

Bitboard rook_attacks_slow(int sq, Bitboard occ) {
    int r = sq >> 3, f = sq & 7;
    Bitboard a = 0;
    for (int nr = r + 1; nr <= 7; ++nr) { Bitboard b = 1ULL << (nr * 8 + f); a |= b; if (occ & b) break; }
    for (int nr = r - 1; nr >= 0; --nr) { Bitboard b = 1ULL << (nr * 8 + f); a |= b; if (occ & b) break; }
    for (int nf = f + 1; nf <= 7; ++nf) { Bitboard b = 1ULL << (r * 8 + nf); a |= b; if (occ & b) break; }
    for (int nf = f - 1; nf >= 0; --nf) { Bitboard b = 1ULL << (r * 8 + nf); a |= b; if (occ & b) break; }
    return a;
}

Bitboard bishop_attacks_slow(int sq, Bitboard occ) {
    int r = sq >> 3, f = sq & 7;
    Bitboard a = 0;
    for (int nr = r + 1, nf = f + 1; nr <= 7 && nf <= 7; ++nr, ++nf) { Bitboard b = 1ULL << (nr * 8 + nf); a |= b; if (occ & b) break; }
    for (int nr = r + 1, nf = f - 1; nr <= 7 && nf >= 0; ++nr, --nf) { Bitboard b = 1ULL << (nr * 8 + nf); a |= b; if (occ & b) break; }
    for (int nr = r - 1, nf = f + 1; nr >= 0 && nf <= 7; --nr, ++nf) { Bitboard b = 1ULL << (nr * 8 + nf); a |= b; if (occ & b) break; }
    for (int nr = r - 1, nf = f - 1; nr >= 0 && nf >= 0; --nr, --nf) { Bitboard b = 1ULL << (nr * 8 + nf); a |= b; if (occ & b) break; }
    return a;
}

void init_magics(bool is_rook) {
    Bitboard* table = is_rook ? ROOK_ATTACK_TABLE : BISHOP_ATTACK_TABLE;
    Magic* magics = is_rook ? ROOK_MAGICS : BISHOP_MAGICS;
    const uint64_t* nums = is_rook ? ROOK_MAGIC_NUMS : BISHOP_MAGIC_NUMS;

    size_t offset = 0;
    for (int sq = 0; sq < SQ_NB; ++sq) {
        Bitboard mask = is_rook ? rook_mask(sq) : bishop_mask(sq);
        int bits = popcount(mask);
        int shift = 64 - bits;
        size_t size = size_t(1) << bits;

        magics[sq].mask = mask;
        magics[sq].magic = nums[sq];
        magics[sq].attacks = table + offset;
        magics[sq].shift = shift;

        Bitboard sub = 0;
        do {
            size_t idx = static_cast<size_t>((sub * nums[sq]) >> shift);
            table[offset + idx] = is_rook ? rook_attacks_slow(sq, sub) : bishop_attacks_slow(sq, sub);
            sub = (sub - mask) & mask;
        } while (sub != 0);

        offset += size;
    }
}

} // namespace

void init() {
    for (int i = 0; i < 8; ++i) {
        FILE_BB[i] = FILE_A_BB << i;
        RANK_BB[i] = RANK_1_BB << (8 * i);
    }
    for (int f = 0; f < 8; ++f) {
        Bitboard adj = 0;
        if (f > 0) adj |= FILE_BB[f - 1];
        if (f < 7) adj |= FILE_BB[f + 1];
        ADJACENT_FILES_BB[f] = adj;
    }

    static constexpr int KNIGHT_DR[8] = {-2, -2, -1, -1,  1,  1,  2,  2};
    static constexpr int KNIGHT_DF[8] = {-1,  1, -2,  2, -2,  2, -1,  1};
    static constexpr int KING_DR[8]   = {-1, -1, -1,  0,  0,  1,  1,  1};
    static constexpr int KING_DF[8]   = {-1,  0,  1, -1,  1, -1,  0,  1};

    for (int sq = 0; sq < SQ_NB; ++sq) {
        int r = sq >> 3;
        int f = sq & 7;

        // Pawn attacks
        Bitboard wp = 0, bp = 0;
        if (r < 7) {
            if (f > 0) wp |= square_bb(make_square(f - 1, r + 1));
            if (f < 7) wp |= square_bb(make_square(f + 1, r + 1));
        }
        if (r > 0) {
            if (f > 0) bp |= square_bb(make_square(f - 1, r - 1));
            if (f < 7) bp |= square_bb(make_square(f + 1, r - 1));
        }
        PAWN_ATTACKS[WHITE][sq] = wp;
        PAWN_ATTACKS[BLACK][sq] = bp;

        // Knight attacks
        Bitboard kn = 0;
        for (int i = 0; i < 8; ++i) {
            int nr = r + KNIGHT_DR[i];
            int nf = f + KNIGHT_DF[i];
            if (nr >= 0 && nr <= 7 && nf >= 0 && nf <= 7) {
                kn |= square_bb(make_square(nf, nr));
            }
        }
        KNIGHT_ATTACKS[sq] = kn;

        // King attacks
        Bitboard kg = 0;
        for (int i = 0; i < 8; ++i) {
            int nr = r + KING_DR[i];
            int nf = f + KING_DF[i];
            if (nr >= 0 && nr <= 7 && nf >= 0 && nf <= 7) {
                kg |= square_bb(make_square(nf, nr));
            }
        }
        KING_ATTACKS[sq] = kg;

        // King ring: king + 8 neighbors + 1 extra rank forward
        Bitboard wring = kg | square_bb(static_cast<Square>(sq));
        Bitboard bring = wring;
        if (r + 2 <= 7) {
            for (int df = -1; df <= 1; ++df) {
                int nf = f + df;
                if (nf >= 0 && nf <= 7) wring |= square_bb(make_square(nf, r + 2));
            }
        }
        if (r - 2 >= 0) {
            for (int df = -1; df <= 1; ++df) {
                int nf = f + df;
                if (nf >= 0 && nf <= 7) bring |= square_bb(make_square(nf, r - 2));
            }
        }
        KING_RING[WHITE][sq] = wring;
        KING_RING[BLACK][sq] = bring;

        // Forward file, passed pawn, and outpost masks
        Bitboard wf = 0, bf = 0;
        for (int nr = r + 1; nr <= 7; ++nr) wf |= RANK_BB[nr];
        for (int nr = r - 1; nr >= 0; --nr) bf |= RANK_BB[nr];
        FORWARD_FILE_BB[WHITE][sq] = wf & FILE_BB[f];
        FORWARD_FILE_BB[BLACK][sq] = bf & FILE_BB[f];
        Bitboard span = FILE_BB[f] | ADJACENT_FILES_BB[f];
        PASSED_MASK[WHITE][sq] = wf & span;
        PASSED_MASK[BLACK][sq] = bf & span;
        OUTPOST_MASK[WHITE][sq] = wf & ADJACENT_FILES_BB[f];
        OUTPOST_MASK[BLACK][sq] = bf & ADJACENT_FILES_BB[f];
    }

    init_magics(true);
    init_magics(false);

    // Line and between bitboards
    for (int s1 = 0; s1 < SQ_NB; ++s1) {
        Square sq1 = static_cast<Square>(s1);
        Bitboard b1 = square_bb(sq1);
        for (int s2 = 0; s2 < SQ_NB; ++s2) {
            Square sq2 = static_cast<Square>(s2);
            Bitboard b2 = square_bb(sq2);
            BETWEEN_BB[s1][s2] = 0;
            LINE_BB[s1][s2] = 0;
            if (s1 == s2) continue;

            if (rook_attacks(sq1, 0) & b2) {
                LINE_BB[s1][s2] = (rook_attacks(sq1, 0) & rook_attacks(sq2, 0)) | b1 | b2;
                BETWEEN_BB[s1][s2] = rook_attacks(sq1, b2) & rook_attacks(sq2, b1);
            } else if (bishop_attacks(sq1, 0) & b2) {
                LINE_BB[s1][s2] = (bishop_attacks(sq1, 0) & bishop_attacks(sq2, 0)) | b1 | b2;
                BETWEEN_BB[s1][s2] = bishop_attacks(sq1, b2) & bishop_attacks(sq2, b1);
            }
        }
    }
}

} // namespace vijo::bb
