use crate::bitboard::{
    bishop_attacks, center_manhattan, chebyshev_dist, king_attacks, knight_attacks,
    pop_lsb, rel_rank, rook_attacks, tables, FILES, FILE_D, FILE_E, RANKS,
};
use crate::board::Board;
use crate::types::{make_sq, sq_file, sq_rank, Color, PieceType};

pub const PIECE_MG: [i32; 6] = [95, 325, 340, 495, 965, 0];
pub const PIECE_EG: [i32; 6] = [105, 305, 325, 520, 960, 0];
pub const STD_MAT: [i32; 6] = [100, 320, 330, 500, 900, 0];
pub const PHASE_WEIGHT: [i32; 6] = [0, 1, 1, 2, 4, 0];

// PSTs written rank 8 (top) to rank 1 (bottom).
#[rustfmt::skip]
const PST_PAWN_MG: [i32; 64] = [
     0,   0,   0,   0,   0,   0,   0,   0,
    98, 134,  61,  95,  68, 126,  34, -11,
    -6,   7,  26,  31,  65,  56,  25, -20,
   -14,  13,   6,  21,  23,  12,  17, -23,
   -27,  -2,  -5,  12,  17,   6,  10, -25,
   -26,  -4,  -4, -10,   3,   3,  33, -12,
   -35,  -1, -20, -23, -15,  24,  38, -22,
     0,   0,   0,   0,   0,   0,   0,   0,
];

#[rustfmt::skip]
const PST_PAWN_EG: [i32; 64] = [
     0,   0,   0,   0,   0,   0,   0,   0,
   178, 173, 158, 134, 147, 132, 165, 187,
    94, 100,  85,  67,  56,  53,  82,  84,
    32,  24,  13,   5,  -2,   4,  17,  17,
    13,   9,  -3,  -7,  -7,  -8,   3,  -1,
     4,   7,  -6,   1,   0,  -5,  -1,  -8,
    13,   8,   8,  10,  13,   0,   2,  -7,
     0,   0,   0,   0,   0,   0,   0,   0,
];

#[rustfmt::skip]
const PST_KNIGHT_MG: [i32; 64] = [
  -167, -89, -34, -49,  61, -97, -15,-107,
   -73, -41,  72,  36,  23,  62,   7, -17,
   -47,  60,  37,  65,  84, 129,  73,  44,
    -9,  17,  19,  53,  37,  69,  18,  22,
   -13,   4,  16,  13,  28,  19,  21,  -8,
   -23,  -9,  12,  10,  19,  17,  25, -16,
   -29, -53, -12,  -3,  -1,  18, -14, -19,
  -105, -21, -58, -33, -17, -28, -19, -23,
];

#[rustfmt::skip]
const PST_KNIGHT_EG: [i32; 64] = [
   -58, -38, -13, -28, -31, -27, -63, -99,
   -25,  -8, -25,  -2,  -9, -25, -24, -52,
   -24, -20,  10,   9,  -1,  -9, -19, -41,
   -17,   3,  22,  22,  22,  11,   8, -18,
   -18,  -6,  16,  25,  16,  17,   4, -18,
   -23,  -3,  -1,  15,  10,  -3, -20, -22,
   -42, -20, -10,  -5,  -2, -20, -23, -44,
   -29, -51, -23, -15, -22, -18, -50, -64,
];

#[rustfmt::skip]
const PST_BISHOP_MG: [i32; 64] = [
   -29,   4, -82, -37, -25, -42,   7,  -8,
   -26,  16, -18, -13,  30,  59,  18, -47,
   -16,  37,  43,  40,  35,  50,  37,  -2,
    -4,   5,  19,  50,  37,  37,   7,  -2,
    -6,  13,  13,  26,  34,  12,  10,   4,
     0,  15,  15,  15,  14,  27,  18,  10,
     4,  15,  16,   0,   7,  21,  33,   1,
   -33,  -3, -14, -21, -13, -12, -39, -21,
];

#[rustfmt::skip]
const PST_BISHOP_EG: [i32; 64] = [
   -14, -21, -11,  -8,  -7,  -9, -17, -24,
    -8,  -4,   7, -12,  -3, -13,  -4, -14,
     2,  -8,   0,  -1,  -2,   6,   0,   4,
    -3,   9,  12,   9,  14,  10,   3,   2,
    -6,   3,  13,  19,   7,  10,  -3,  -9,
   -12,  -3,   8,  10,  13,   3,  -7, -15,
   -14, -18,  -7,  -1,   4,  -9, -15, -27,
   -23,  -9, -23,  -5,  -9, -16,  -5, -17,
];

#[rustfmt::skip]
const PST_ROOK_MG: [i32; 64] = [
    32,  42,  32,  51,  63,   9,  31,  43,
    27,  32,  58,  62,  80,  67,  26,  44,
    -5,  19,  26,  36,  17,  45,  61,  16,
   -24, -11,   7,  26,  24,  35,  -8, -20,
   -36, -26, -12,  -1,   9,  -7,   6, -23,
   -45, -25, -16, -17,   3,   0,  -5, -33,
   -44, -16, -20,  -9,  -1,  11,  -6, -71,
   -19, -13,   1,  17,  16,   7, -37, -26,
];

#[rustfmt::skip]
const PST_ROOK_EG: [i32; 64] = [
    13,  10,  18,  15,  12,  12,   8,   5,
    11,  13,  13,  11,  -3,   3,   8,   3,
     7,   7,   7,   5,   4,  -3,  -5,  -3,
     4,   3,  13,   1,   2,   1,  -1,   2,
     3,   5,   8,   4,  -5,  -6,  -8, -11,
    -4,   0,  -5,  -1,  -7, -12,  -8, -16,
    -6,  -6,   0,   2,  -9,  -9, -11,  -3,
    -9,   2,   3,  -1,  -5, -13,   4, -20,
];

#[rustfmt::skip]
const PST_QUEEN_MG: [i32; 64] = [
   -28,   0,  29,  12,  59,  44,  43,  45,
   -24, -39,  -5,   1, -16,  57,  28,  54,
   -13, -17,   7,   8,  29,  56,  47,  57,
   -27, -27, -16, -16,  -1,  17,  -2,   1,
    -9, -26,  -9, -10,  -2,  -4,   3,  -3,
   -14,   2, -11,  -2,  -5,   2,  14,   5,
   -35,  -8,  11,   2,   8,  15,  -3,   1,
    -1, -18,  -9,  10, -15, -25, -31, -50,
];

#[rustfmt::skip]
const PST_QUEEN_EG: [i32; 64] = [
    -9,  22,  22,  27,  27,  19,  10,  20,
   -17,  20,  32,  41,  58,  25,  30,   0,
   -20,   6,   9,  49,  47,  35,  19,   9,
     3,  22,  24,  45,  57,  40,  57,  36,
   -18,  28,  19,  47,  31,  34,  39,  23,
   -16, -27,  15,   6,   9,  17,  10,   5,
   -22, -23, -30, -16, -16, -23, -36, -32,
   -33, -28, -22, -43,  -5, -32, -20, -41,
];

#[rustfmt::skip]
const PST_KING_MG: [i32; 64] = [
   -65,  23,  16, -15, -56, -34,   2,  13,
    29,  -1, -20,  -7,  -8,  -4, -38, -29,
    -9,  24,   2, -16, -20,   6,  22, -22,
   -17, -20, -12, -27, -30, -25, -14, -36,
   -49,  -1, -27, -39, -46, -44, -33, -51,
   -14, -14, -22, -46, -44, -30, -15, -27,
     1,   7,  -8, -64, -43, -16,   9,   8,
   -15,  36,  12, -54,   8, -28,  24,  14,
];

#[rustfmt::skip]
const PST_KING_EG: [i32; 64] = [
   -74, -35, -18, -18, -11,  15,   4, -17,
   -12,  17,  14,  17,  17,  38,  23,  11,
    10,  17,  23,  15,  20,  45,  44,  13,
    -8,  22,  24,  27,  26,  33,  26,   3,
   -18,  -4,  21,  24,  27,  23,   9, -11,
   -19,  -3,  11,  21,  23,  16,   7,  -9,
   -27, -11,   4,  13,  14,   4,  -5, -17,
   -53, -33, -21, -11, -28, -14, -24, -43,
];

#[inline(always)]
fn pst_idx(c: Color, sq: u8) -> usize {
    match c {
        Color::White => (sq ^ 56) as usize,
        Color::Black => sq as usize,
    }
}

#[inline(always)]
pub fn piece_sq_mg(c: Color, pt: PieceType, sq: u8) -> i32 {
    let pi = pst_idx(c, sq);
    let pst = match pt {
        PieceType::Pawn => PST_PAWN_MG[pi],
        PieceType::Knight => PST_KNIGHT_MG[pi],
        PieceType::Bishop => PST_BISHOP_MG[pi],
        PieceType::Rook => PST_ROOK_MG[pi],
        PieceType::Queen => PST_QUEEN_MG[pi],
        PieceType::King => PST_KING_MG[pi],
    };
    PIECE_MG[pt.idx()] + pst
}

#[inline(always)]
pub fn piece_sq_eg(c: Color, pt: PieceType, sq: u8) -> i32 {
    let pi = pst_idx(c, sq);
    let pst = match pt {
        PieceType::Pawn => PST_PAWN_EG[pi],
        PieceType::Knight => PST_KNIGHT_EG[pi],
        PieceType::Bishop => PST_BISHOP_EG[pi],
        PieceType::Rook => PST_ROOK_EG[pi],
        PieceType::Queen => PST_QUEEN_EG[pi],
        PieceType::King => PST_KING_EG[pi],
    };
    PIECE_EG[pt.idx()] + pst
}

const ATTACK_UNITS: [i32; 6] = [0, 2, 2, 4, 7, 0];

#[derive(Copy, Clone)]
pub struct PawnEntry {
    pub key: u64,
    pub mg: [i32; 2],
    pub eg: [i32; 2],
    pub passed_bb: [u64; 2],
    pub semi_open: [u8; 2],
}

impl Default for PawnEntry {
    fn default() -> Self {
        Self {
            key: u64::MAX,
            mg: [0; 2],
            eg: [0; 2],
            passed_bb: [0; 2],
            semi_open: [0; 2],
        }
    }
}

pub struct PawnTable {
    entries: Vec<PawnEntry>,
    mask: usize,
}

impl PawnTable {
    pub fn new() -> Self {
        let size = 16384;
        Self {
            entries: vec![PawnEntry::default(); size],
            mask: size - 1,
        }
    }

    pub fn clear(&mut self) {
        for e in &mut self.entries {
            *e = PawnEntry::default();
        }
    }

    #[inline(always)]
    pub fn probe_or_eval(&mut self, board: &Board) -> PawnEntry {
        let idx = (board.pawn_hash as usize) & self.mask;
        let cached = self.entries[idx];
        if cached.key == board.pawn_hash {
            return cached;
        }
        let computed = eval_pawns(board);
        self.entries[idx] = computed;
        computed
    }
}

impl Default for PawnTable {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Debug)]
pub struct EvalSummary {
    pub phase_name: String,
    pub phase: i32,
    pub material_cp: i32,
    pub eval_cp: i32,
    pub king_safety_us: String,
    pub king_safety_them: String,
    pub passed_pawns_us: u32,
    pub passed_pawns_them: u32,
    pub plan: String,
}

#[inline(always)]
pub fn game_phase(board: &Board) -> i32 {
    board.phase_raw.min(24)
}

#[inline(always)]
pub fn material_cp_for(board: &Board, side: Color) -> i32 {
    match side {
        Color::White => board.mat_std[0] - board.mat_std[1],
        Color::Black => board.mat_std[1] - board.mat_std[0],
    }
}

#[inline(always)]
fn all_pawn_attacks(pawns: u64, c: Color) -> u64 {
    match c {
        Color::White => ((pawns & !FILES[0]) << 7) | ((pawns & !FILES[7]) << 9),
        Color::Black => ((pawns & !FILES[0]) >> 9) | ((pawns & !FILES[7]) >> 7),
    }
}

fn eval_pawns(board: &Board) -> PawnEntry {
    let t = tables();
    let mut mg = [0i32; 2];
    let mut eg = [0i32; 2];
    let mut passed_bb = [0u64; 2];
    let mut semi_open = [0u8; 2];

    let pawn_att = [
        all_pawn_attacks(board.pieces[0][0], Color::White),
        all_pawn_attacks(board.pieces[1][0], Color::Black),
    ];

    let center4 = (FILE_D | FILE_E) & (RANKS[3] | RANKS[4]);
    let ext_center =
        (FILES[2] | FILE_D | FILE_E | FILES[5]) & (RANKS[2] | RANKS[3] | RANKS[4] | RANKS[5]);

    for ci in 0..2 {
        let c = if ci == 0 { Color::White } else { Color::Black };
        let opp = 1 - ci;
        let our_pawns = board.pieces[ci][0];
        let their_pawns = board.pieces[opp][0];
        let opp_pawn_att = pawn_att[opp];

        for f in 0..8 {
            if (our_pawns & FILES[f]) == 0 {
                semi_open[ci] |= 1u8 << f;
            }
        }

        let mut pawns = our_pawns;
        while pawns != 0 {
            let sq = pop_lsb(&mut pawns);
            let sq_bit = 1u64 << sq;

            let f = sq_file(sq) as usize;
            let raw_r = sq_rank(sq) as usize;
            let r = rel_rank(c, sq);

            // Doubled pawn
            let same_file_ahead = match c {
                Color::White => {
                    let mut mask = 0u64;
                    for rr in (raw_r + 1)..8 {
                        mask |= RANKS[rr];
                    }
                    FILES[f] & mask
                }
                Color::Black => {
                    let mut mask = 0u64;
                    for rr in 0..raw_r {
                        mask |= RANKS[rr];
                    }
                    FILES[f] & mask
                }
            };
            if (our_pawns & same_file_ahead) != 0 {
                mg[ci] -= 12;
                eg[ci] -= 18;
            }

            // Phalanx & chain support
            let phalanx = (our_pawns & t.adj_files[f] & RANKS[raw_r]) != 0;
            let supported = (pawn_att[ci] & sq_bit) != 0;
            if phalanx {
                mg[ci] += 7 + (r as i32) * 2;
                eg[ci] += 7 + (r as i32) * 2;
            }
            if supported {
                mg[ci] += 8;
                eg[ci] += 9;
            }

            // Isolated or backward pawn
            let is_isolated = (our_pawns & t.adj_files[f]) == 0;
            if is_isolated {
                mg[ci] -= 15;
                eg[ci] -= 20;
                if (their_pawns & FILES[f]) == 0 {
                    mg[ci] -= 6;
                }
            } else {
                let stop_sq = match c {
                    Color::White => sq + 8,
                    Color::Black => sq - 8,
                };
                if (opp_pawn_att & (1u64 << stop_sq)) != 0 {
                    let mut support_ranks = 0u64;
                    for rr in 0..=raw_r {
                        let actual_r = match c {
                            Color::White => rr,
                            Color::Black => 7 - rr,
                        };
                        support_ranks |= RANKS[actual_r];
                    }
                    if (our_pawns & t.adj_files[f] & support_ranks) == 0 {
                        mg[ci] -= 12;
                        eg[ci] -= 14;
                    }
                }
            }

            // Passed pawn
            if (their_pawns & t.passed_mask[ci][sq as usize]) == 0 {
                passed_bb[ci] |= sq_bit;
                const PASS_MG: [i32; 8] = [0, 6, 12, 24, 48, 88, 150, 0];
                const PASS_EG: [i32; 8] = [0, 14, 28, 56, 110, 200, 330, 0];
                let mut pm = PASS_MG[r as usize];
                let mut pe = PASS_EG[r as usize];

                if supported {
                    pm += 14;
                    pe += 26 + (r as i32) * 4;
                }
                if phalanx {
                    pm += 12;
                    pe += 22 + (r as i32) * 3;
                }
                mg[ci] += pm;
                eg[ci] += pe;
            }
        }

        // Central pawn presence & control
        mg[ci] += 14 * (our_pawns & center4).count_ones() as i32;
        mg[ci] += 7 * (pawn_att[ci] & center4).count_ones() as i32;
        mg[ci] += 4 * (our_pawns & ext_center).count_ones() as i32;
    }

    PawnEntry {
        key: board.pawn_hash,
        mg,
        eg,
        passed_bb,
        semi_open,
    }
}

pub fn evaluate(board: &Board) -> i32 {
    let pe = eval_pawns(board);
    evaluate_core(board, &pe)
}

pub fn evaluate_fast(board: &Board, pawn_table: &mut PawnTable) -> i32 {
    let pe = pawn_table.probe_or_eval(board);
    evaluate_core(board, &pe)
}

fn evaluate_core(board: &Board, pe: &PawnEntry) -> i32 {
    const DARK_SQUARES: u64 = 0xAA55_AA55_AA55_AA55;
    let t = tables();
    let phase = game_phase(board);
    let mut mg = [board.psqt_mg[0] + pe.mg[0], board.psqt_mg[1] + pe.mg[1]];
    let mut eg = [board.psqt_eg[0] + pe.eg[0], board.psqt_eg[1] + pe.eg[1]];

    let pawn_att = [
        all_pawn_attacks(board.pieces[0][0], Color::White),
        all_pawn_attacks(board.pieces[1][0], Color::Black),
    ];

    let all_pawns = board.pieces[0][0] | board.pieces[1][0];
    let ksq = [board.king_sq(Color::White), board.king_sq(Color::Black)];
    let king_att = [king_attacks(ksq[0]), king_attacks(ksq[1])];

    let mut kz_units = [0i32; 2];
    let mut kz_attackers = [0i32; 2];

    let mut knight_att_bb = [0u64; 2];
    let mut bishop_att_bb = [0u64; 2];
    let mut rook_att_bb = [0u64; 2];
    let mut queen_att_bb = [0u64; 2];
    let mut minor_att = [0u64; 2];
    let mut all_att = [pawn_att[0] | king_att[0], pawn_att[1] | king_att[1]];

    for ci in 0..2 {
        let c = if ci == 0 { Color::White } else { Color::Black };
        let opp = 1 - ci;
        let opp_c = c.flip();
        let our_occ = board.occ[ci];
        let their_pawns = board.pieces[opp][0];
        let our_pawns = board.pieces[ci][0];
        let opp_pawn_att = pawn_att[opp];
        let opp_kz = t.king_zone[opp][ksq[opp] as usize];
        let opp_non_pawn_bb =
            board.occ[opp] & !board.pieces[opp][0] & !board.pieces[opp][5];

        // Dynamic passed-pawn terms (king proximity, blockades, rook behind, unstoppable)
        let mut passed = pe.passed_bb[ci];
        while passed != 0 {
            let sq = pop_lsb(&mut passed);
            let f = sq_file(sq) as usize;
            let raw_r = sq_rank(sq) as usize;
            let r = rel_rank(c, sq);
            let stop_sq = match c {
                Color::White => sq + 8,
                Color::Black => sq - 8,
            };

            if (board.occ[opp] & (1u64 << stop_sq)) != 0 {
                mg[ci] -= 14;
                eg[ci] -= 28;
            } else if (board.occ[ci] & (1u64 << stop_sq)) != 0 {
                eg[ci] -= 10;
            }

            let our_k_dist = chebyshev_dist(ksq[ci], stop_sq);
            let their_k_dist = chebyshev_dist(ksq[opp], stop_sq);
            eg[ci] += (their_k_dist - our_k_dist) * (r as i32 * 5);
            if our_k_dist <= 1 {
                eg[ci] += 10 + (r as i32) * 3;
            }

            // Connected passer bonus when adjacent passed pawn exists
            if (pe.passed_bb[ci] & t.adj_files[f]) != 0 {
                mg[ci] += 8;
                eg[ci] += 18 + (r as i32) * 4;
            }

            // Rook behind passed pawn (Tarrasch rule)
            let behind_mask = match c {
                Color::White => {
                    let mut m = 0u64;
                    for rr in 0..raw_r {
                        m |= RANKS[rr];
                    }
                    FILES[f] & m
                }
                Color::Black => {
                    let mut m = 0u64;
                    for rr in (raw_r + 1)..8 {
                        m |= RANKS[rr];
                    }
                    FILES[f] & m
                }
            };
            if (board.pieces[ci][3] & behind_mask) != 0 {
                mg[ci] += 14;
                eg[ci] += 28;
            }
            if (board.pieces[opp][3] & behind_mask) != 0 {
                mg[ci] -= 10;
                eg[ci] -= 22;
            }

            // Unstoppable passer (Rule of the Square) when opponent has no non-pawn pieces
            if opp_non_pawn_bb == 0 {
                let file_ahead = t.passed_mask[ci][sq as usize] & FILES[f];
                if (board.all_occ & file_ahead) == 0 {
                    let steps = if r == 1 { 5 } else { 7 - r as i32 };
                    let promo_sq = make_sq(f as u8, if ci == 0 { 7 } else { 0 });
                    let opp_k_dist = chebyshev_dist(ksq[opp], promo_sq);
                    let turn_adjust = if board.side == opp_c { 1 } else { 0 };
                    if opp_k_dist > steps + turn_adjust {
                        eg[ci] += 550 + (6 - steps.min(6)) * 30;
                    }
                }
            }
        }

        // Knights
        let mut knights = board.pieces[ci][1];
        while knights != 0 {
            let sq = pop_lsb(&mut knights);
            let raw_att = knight_attacks(sq);
            knight_att_bb[ci] |= raw_att;
            minor_att[ci] |= raw_att;
            all_att[ci] |= raw_att;

            let att = raw_att & !our_occ;
            let safe_mob = (att & !opp_pawn_att).count_ones() as i32;
            mg[ci] += safe_mob * 4;
            eg[ci] += safe_mob * 4;

            if (att & opp_kz) != 0 {
                kz_attackers[ci] += 1;
                kz_units[ci] += ATTACK_UNITS[1];
            }

            let r = rel_rank(c, sq);
            let f = sq_file(sq) as usize;
            if (3..=5).contains(&r) && (pawn_att[ci] & (1u64 << sq)) != 0 {
                let enemy_ahead_adj =
                    their_pawns & t.passed_mask[ci][sq as usize] & t.adj_files[f];
                if enemy_ahead_adj == 0 {
                    mg[ci] += 28;
                    eg[ci] += 18;
                }
            }
        }

        // Bishops
        let bishops_bb = board.pieces[ci][2];
        if bishops_bb.count_ones() >= 2 {
            mg[ci] += 34;
            eg[ci] += 50;
        }
        let mut bishops = bishops_bb;
        while bishops != 0 {
            let sq = pop_lsb(&mut bishops);
            let raw_att = bishop_attacks(sq, board.all_occ);
            bishop_att_bb[ci] |= raw_att;
            minor_att[ci] |= raw_att;
            all_att[ci] |= raw_att;

            let att = raw_att & !our_occ;
            let safe_mob = (att & !opp_pawn_att).count_ones() as i32;
            mg[ci] += safe_mob * 4;
            eg[ci] += safe_mob * 5;

            if (att & opp_kz) != 0 {
                kz_attackers[ci] += 1;
                kz_units[ci] += ATTACK_UNITS[2];
            }

            let r = rel_rank(c, sq);
            let f = sq_file(sq) as usize;
            if (3..=4).contains(&r) && (pawn_att[ci] & (1u64 << sq)) != 0 {
                let enemy_ahead_adj =
                    their_pawns & t.passed_mask[ci][sq as usize] & t.adj_files[f];
                if enemy_ahead_adj == 0 {
                    mg[ci] += 16;
                    eg[ci] += 12;
                }
            }
        }

        // Rooks
        let rooks_bb = board.pieces[ci][3];
        let mut rooks = rooks_bb;
        let mut rook_sqs = [64u8; 4];
        let mut r_cnt = 0usize;
        while rooks != 0 {
            let sq = pop_lsb(&mut rooks);
            if r_cnt < 4 {
                rook_sqs[r_cnt] = sq;
                r_cnt += 1;
            }
            let raw_att = rook_attacks(sq, board.all_occ);
            rook_att_bb[ci] |= raw_att;
            all_att[ci] |= raw_att;

            let att = raw_att & !our_occ;
            let safe_mob = (att & !opp_pawn_att).count_ones() as i32;
            mg[ci] += safe_mob * 2;
            eg[ci] += safe_mob * 4;

            if (att & opp_kz) != 0 {
                kz_attackers[ci] += 1;
                kz_units[ci] += ATTACK_UNITS[3];
            }

            let f = sq_file(sq) as usize;
            let our_semi = (pe.semi_open[ci] & (1u8 << f)) != 0;
            let their_semi = (pe.semi_open[opp] & (1u8 << f)) != 0;
            if our_semi && their_semi {
                mg[ci] += 26;
                eg[ci] += 16;
            } else if our_semi {
                mg[ci] += 14;
                eg[ci] += 10;
            }

            if rel_rank(c, sq) == 6 {
                mg[ci] += 22;
                eg[ci] += 34;
            }
        }
        if r_cnt >= 2 {
            let a = rook_sqs[0];
            let b = rook_sqs[1];
            if (sq_rank(a) == sq_rank(b) || sq_file(a) == sq_file(b))
                && (t.between[a as usize][b as usize] & board.all_occ) == 0
            {
                mg[ci] += 14;
                eg[ci] += 12;
            }
            if sq_file(a) == sq_file(b) && (pe.semi_open[ci] & (1u8 << sq_file(a))) != 0 {
                mg[ci] += 10;
                eg[ci] += 10;
            }
        }

        // Queens
        let home_rank = if ci == 0 { RANKS[0] } else { RANKS[7] };
        let minors = board.pieces[ci][1] | board.pieces[ci][2];
        let undeveloped_minors = (minors & home_rank).count_ones() as i32;

        let mut queens = board.pieces[ci][4];
        while queens != 0 {
            let sq = pop_lsb(&mut queens);
            let raw_att = bishop_attacks(sq, board.all_occ) | rook_attacks(sq, board.all_occ);
            queen_att_bb[ci] |= raw_att;
            all_att[ci] |= raw_att;

            let att = raw_att & !our_occ;
            let safe_mob = (att & !opp_pawn_att).count_ones() as i32;
            mg[ci] += safe_mob;
            eg[ci] += safe_mob * 2;

            if (att & opp_kz) != 0 {
                kz_attackers[ci] += 1;
                kz_units[ci] += ATTACK_UNITS[4];
            }

            if rel_rank(c, sq) >= 2 && undeveloped_minors >= 2 {
                mg[ci] -= 20;
            }
        }

        mg[ci] -= undeveloped_minors * 11;

        // King safety: pawn shield integrity, open files near king, and rank-weighted pawn storm
        let kf = sq_file(ksq[ci]) as usize;
        let kr = rel_rank(c, ksq[ci]);
        let has_opp_queens = board.pieces[opp][4] != 0;
        if has_opp_queens {
            let rights_mask = if ci == 0 { 3 } else { 12 };
            if (3..=4).contains(&kf) && kr == 0 {
                if (board.castling & rights_mask) == 0 {
                    mg[ci] -= 36;
                } else {
                    mg[ci] -= 14;
                }
            } else if kr == 0 && kf == 5 && (board.castling & rights_mask) == 0 {
                let corner_r = if ci == 0 { 1u64 << 7 } else { 1u64 << 63 };
                if (board.pieces[ci][3] & corner_r) != 0 {
                    mg[ci] -= 26;
                }
            }

            if kf <= 2 || kf >= 5 {
                let shield_r1 = if ci == 0 { RANKS[1] } else { RANKS[6] };
                let shield_r2 = if ci == 0 { RANKS[2] } else { RANKS[5] };
                let fianchetto_g = if ci == 0 { 1u64 << 14 } else { 1u64 << 54 };
                let fianchetto_b = if ci == 0 { 1u64 << 9 } else { 1u64 << 49 };
                let start_f = kf.saturating_sub(1);
                let end_f = (kf + 1).min(7);
                for ff in start_f..=end_f {
                    let f_mask = FILES[ff];
                    if (our_pawns & f_mask & shield_r1) != 0 {
                        mg[ci] += 15;
                    } else if (our_pawns & f_mask & shield_r2) != 0 {
                        if (ff == 6 && (board.pieces[ci][2] & fianchetto_g) != 0)
                            || (ff == 1 && (board.pieces[ci][2] & fianchetto_b) != 0)
                        {
                            mg[ci] += 10;
                        } else if ff == 5 || ff == 2 {
                            mg[ci] -= 15;
                        } else {
                            mg[ci] -= 5;
                        }
                    } else {
                        mg[ci] -= 16;
                    }
                    let center_penalty = if ff == kf { 8 } else { 0 };
                    if (all_pawns & f_mask) == 0 {
                        mg[ci] -= 26 + center_penalty;
                    } else if (our_pawns & f_mask) == 0 {
                        mg[ci] -= 14 + center_penalty / 2;
                    }
                }
            }

            // Rank-weighted pawn storm toward enemy castled king
            let okf = sq_file(ksq[opp]) as usize;
            if okf <= 2 || okf >= 5 {
                let storm_r4 = if ci == 0 { RANKS[3] } else { RANKS[4] };
                let storm_r5 = if ci == 0 { RANKS[4] } else { RANKS[3] };
                let storm_r6 = if ci == 0 { RANKS[5] } else { RANKS[2] };
                let sf0 = okf.saturating_sub(1);
                let sf1 = (okf + 1).min(7);
                for ff in sf0..=sf1 {
                    let fp = our_pawns & FILES[ff];
                    let no_shield = (their_pawns & FILES[ff]) == 0;
                    let mult = if no_shield { 2 } else { 1 };
                    if (fp & storm_r6) != 0 {
                        mg[ci] += 18 * mult;
                    } else if (fp & storm_r5) != 0 {
                        mg[ci] += 12 * mult;
                    } else if (fp & storm_r4) != 0 {
                        mg[ci] += 6 * mult;
                    }
                }
            }
        }
    }

    // Second pass using completed attack maps: safe checks + threats + hanging pieces
    for ci in 0..2 {
        let opp = 1 - ci;
        let opp_ksq = ksq[opp];
        let safe_sq = !all_att[opp] & !board.occ[ci];
        let diag_chk = bishop_attacks(opp_ksq, board.all_occ) & safe_sq;
        let ortho_chk = rook_attacks(opp_ksq, board.all_occ) & safe_sq;
        let knight_chk = knight_attacks(opp_ksq) & safe_sq;

        let q_safe = (queen_att_bb[ci] & (diag_chk | ortho_chk)).count_ones() as i32;
        let r_safe = (rook_att_bb[ci] & ortho_chk).count_ones() as i32;
        let b_safe = (bishop_att_bb[ci] & diag_chk).count_ones() as i32;
        let n_safe = (knight_att_bb[ci] & knight_chk).count_ones() as i32;
        let safe_bonus = q_safe * 5 + r_safe * 4 + b_safe * 3 + n_safe * 3;
        if safe_bonus > 0 {
            kz_units[ci] += safe_bonus.min(18);
            if kz_attackers[ci] == 0 {
                kz_attackers[ci] = 1;
            }
        }

        // Own pieces attacked by enemy pawn
        let opp_pawn_att = pawn_att[opp];
        let q_hit_pawn = (board.pieces[ci][4] & opp_pawn_att).count_ones() as i32;
        let r_hit_pawn = (board.pieces[ci][3] & opp_pawn_att).count_ones() as i32;
        let m_hit_pawn = ((board.pieces[ci][1] | board.pieces[ci][2]) & opp_pawn_att)
            .count_ones() as i32;
        let pawn_threat_pen = q_hit_pawn * 65 + r_hit_pawn * 45 + m_hit_pawn * 26;
        if pawn_threat_pen != 0 {
            mg[ci] -= pawn_threat_pen;
            eg[ci] -= pawn_threat_pen;
        }

        // Heavy pieces attacked by enemy minor
        let q_hit_minor = (board.pieces[ci][4] & minor_att[opp]).count_ones() as i32;
        let r_hit_minor = (board.pieces[ci][3] & minor_att[opp]).count_ones() as i32;
        let minor_threat_pen = q_hit_minor * 50 + r_hit_minor * 32;
        if minor_threat_pen != 0 {
            mg[ci] -= minor_threat_pen;
            eg[ci] -= minor_threat_pen;
        }

        // Queen attacked by enemy rook
        if (board.pieces[ci][4] & rook_att_bb[opp]) != 0 {
            mg[ci] -= 40;
            eg[ci] -= 40;
        }

        // Hanging pieces (undefended by any friendly piece and attacked by enemy)
        let non_pawn = board.pieces[ci][1]
            | board.pieces[ci][2]
            | board.pieces[ci][3]
            | board.pieces[ci][4];
        let mut hanging = non_pawn & !all_att[ci] & all_att[opp];
        while hanging != 0 {
            let sq = pop_lsb(&mut hanging);
            let pen = match board.mailbox[sq as usize].map(|(_, p)| p.idx()).unwrap_or(1) {
                4 => 90,
                3 => 62,
                _ => 38,
            };
            mg[ci] -= pen;
            eg[ci] -= (pen * 4) / 5;
        }

        // Knight fork danger awareness
        if board.pieces[opp][1] != 0 {
            let fork_targets = board.pieces[ci][5] | board.pieces[ci][4] | board.pieces[ci][3];
            if fork_targets.count_ones() >= 2 {
                let mut their_knights = board.pieces[opp][1];
                let mut fork_warn = false;
                while their_knights != 0 && !fork_warn {
                    let nsq = pop_lsb(&mut their_knights);
                    let mut jumps = knight_attacks(nsq) & !board.occ[opp] & !pawn_att[ci];
                    while jumps != 0 {
                        let fsq = pop_lsb(&mut jumps);
                        if (knight_attacks(fsq) & fork_targets).count_ones() >= 2 {
                            fork_warn = true;
                            break;
                        }
                    }
                }
                if fork_warn {
                    mg[ci] -= 24;
                    eg[ci] -= 18;
                }
            }
        }
    }

    // Quadratic king-zone attack danger
    for ci in 0..2 {
        if kz_attackers[ci] >= 2 && board.pieces[ci][4] != 0 {
            let danger = ((kz_units[ci] * kz_units[ci] * 3) / 4).min(380);
            mg[ci] += danger;
            eg[ci] += danger / 4;
        } else if kz_attackers[ci] >= 2 {
            let danger = (kz_units[ci] * kz_units[ci] / 3).min(140);
            mg[ci] += danger;
            eg[ci] += danger / 5;
        } else if kz_attackers[ci] == 1 {
            mg[ci] += kz_units[ci] * 3;
        }
    }

    // Endgame & Conversion discipline
    let mat_w_minus_b = material_cp_for(board, Color::White);
    for ci in 0..2 {
        let opp = 1 - ci;
        let edge = if ci == 0 { mat_w_minus_b } else { -mat_w_minus_b };
        if edge >= 200 {
            let opp_non_pawn =
                (board.occ[opp] & !board.pieces[opp][0] & !board.pieces[opp][5]).count_ones()
                    as i32;
            let our_pawn_cnt = board.pieces[ci][0].count_ones() as i32;
            eg[ci] += (7 - opp_non_pawn.min(7)) * 12 + our_pawn_cnt * 7;

            if opp_non_pawn <= 2 || phase <= 6 {
                let cm = center_manhattan(ksq[opp]);
                let kdist = chebyshev_dist(ksq[ci], ksq[opp]);
                let extra = if opp_non_pawn == 0 { 6 } else { 0 };
                eg[ci] += cm * (18 + extra) + (14 - kdist) * (9 + extra / 2);

                // K+B+N vs K corner mop-up toward bishop-color corners
                if opp_non_pawn == 0
                    && our_pawn_cnt == 0
                    && board.pieces[ci][2].count_ones() == 1
                    && board.pieces[ci][1].count_ones() == 1
                    && board.pieces[ci][3] == 0
                    && board.pieces[ci][4] == 0
                {
                    let b_dark = (board.pieces[ci][2] & DARK_SQUARES) != 0;
                    let (c1, c2) = if b_dark { (0u8, 63u8) } else { (7u8, 56u8) };
                    let d_corner =
                        chebyshev_dist(ksq[opp], c1).min(chebyshev_dist(ksq[opp], c2));
                    eg[ci] += (7 - d_corner) * 35;
                }
            }
        }
    }

    let mg_score = mg[0] - mg[1];
    let eg_score = eg[0] - eg[1];
    let mut score = (mg_score * phase + eg_score * (24 - phase)) / 24;

    // Opposite-colored bishop drawishness scaling
    let w_b = board.pieces[0][2];
    let b_b = board.pieces[1][2];
    if w_b.count_ones() == 1 && b_b.count_ones() == 1 {
        let w_dark = (w_b & DARK_SQUARES) != 0;
        let b_dark = (b_b & DARK_SQUARES) != 0;
        if w_dark != b_dark {
            let other_np = board.pieces[0][1]
                | board.pieces[1][1]
                | board.pieces[0][3]
                | board.pieces[1][3]
                | board.pieces[0][4]
                | board.pieces[1][4];
            if other_np == 0 {
                score = (score * 55) / 100;
            } else if (board.pieces[0][1]
                | board.pieces[1][1]
                | board.pieces[0][4]
                | board.pieces[1][4])
                == 0
                && board.pieces[0][3].count_ones() <= 1
                && board.pieces[1][3].count_ones() <= 1
            {
                score = (score * 80) / 100;
            }
        }
    }

    // Drawish material scaling when winning side has no pawns
    let win_ci = if score >= 0 { 0 } else { 1 };
    let lose_ci = 1 - win_ci;
    if board.pieces[win_ci][0] == 0 {
        let win_mat = board.mat_std[win_ci];
        let lose_mat = board.mat_std[lose_ci];
        let diff = win_mat - lose_mat;
        if diff < 400 && board.pieces[win_ci][4] == 0 {
            if win_mat == 640 && board.pieces[win_ci][1].count_ones() == 2 && lose_mat == 0 {
                score = (score * 10) / 100;
            } else {
                score = (score * 30) / 100;
            }
        }
    }

    let tempo = (14 * phase + 6 * (24 - phase)) / 24;
    if board.side == Color::White {
        score + tempo
    } else {
        -score + tempo
    }
}

pub fn analyze_position(board: &Board) -> EvalSummary {
    let t = tables();
    let phase = game_phase(board);
    let phase_name = if phase >= 18 {
        "Opening"
    } else if phase >= 8 {
        "Middlegame"
    } else {
        "Endgame"
    }
    .to_string();

    let us = board.side;
    let them = us.flip();
    let material_cp = material_cp_for(board, us);
    let eval_cp = evaluate(board);

    let mut passed_us = 0u32;
    let mut passed_them = 0u32;
    let mut bb_us = board.pieces[us.idx()][0];
    while bb_us != 0 {
        let sq = pop_lsb(&mut bb_us);
        if (board.pieces[them.idx()][0] & t.passed_mask[us.idx()][sq as usize]) == 0 {
            passed_us += 1;
        }
    }
    let mut bb_them = board.pieces[them.idx()][0];
    while bb_them != 0 {
        let sq = pop_lsb(&mut bb_them);
        if (board.pieces[us.idx()][0] & t.passed_mask[them.idx()][sq as usize]) == 0 {
            passed_them += 1;
        }
    }

    let home_rank_us = if us == Color::White { RANKS[0] } else { RANKS[7] };
    let minors_us = board.pieces[us.idx()][1] | board.pieces[us.idx()][2];
    let undeveloped_us = (minors_us & home_rank_us).count_ones();

    let ksq_us = board.king_sq(us);
    let ksq_them = board.king_sq(them);
    let kf_us = sq_file(ksq_us);
    let kf_them = sq_file(ksq_them);

    let king_safety_us = if phase >= 8 && (3..=4).contains(&kf_us) && rel_rank(us, ksq_us) == 0 {
        "Uncastled in center".to_string()
    } else {
        "Castled / safe".to_string()
    };
    let king_safety_them =
        if phase >= 8 && (3..=4).contains(&kf_them) && rel_rank(them, ksq_them) == 0 {
            "Uncastled in center".to_string()
        } else {
            "Castled / sheltered".to_string()
        };

    let plan = if material_cp >= 200 {
        if passed_us > 0 {
            "Convert material edge by trading pieces and pushing passed pawn".to_string()
        } else {
            "Consolidate extra material, trade pieces safely, and simplify toward winning endgame"
                .to_string()
        }
    } else if material_cp <= -200 {
        "Create active counterplay, keep pieces on the board, and target opponent king or weaknesses"
            .to_string()
    } else if phase >= 16 && undeveloped_us >= 2 {
        "Complete minor-piece development, contest the center, and safeguard the king".to_string()
    } else if phase >= 8 && (3..=4).contains(&kf_us) && rel_rank(us, ksq_us) == 0 && board.castling != 0 {
        "Castle out of the center and connect the rooks".to_string()
    } else if phase >= 8 && (3..=4).contains(&kf_them) && rel_rank(them, ksq_them) == 0 {
        "Open central files and attack the uncastled enemy king".to_string()
    } else if phase < 8 {
        if passed_us > 0 {
            "Activate king toward the center and support passed pawn advance".to_string()
        } else {
            "Centralize king, activate rooks, and create a passed pawn".to_string()
        }
    } else if passed_us > 0 {
        "Improve piece coordination and push passed pawn while keeping king secure".to_string()
    } else {
        "Improve worst-placed piece, contest open files, and probe kingside/queenside targets"
            .to_string()
    };

    EvalSummary {
        phase_name,
        phase,
        material_cp,
        eval_cp,
        king_safety_us,
        king_safety_them,
        passed_pawns_us: passed_us,
        passed_pawns_them: passed_them,
        plan,
    }
}
