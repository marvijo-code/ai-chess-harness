use crate::bitboard::{
    bishop_attacks, center_manhattan, chebyshev_dist, king_attacks, knight_attacks, pop_lsb,
    rel_rank, rook_attacks, tables, FILES, FILE_C, FILE_D, FILE_E, FILE_F, RANKS,
};
use crate::board::Board;
use crate::types::{sq_file, sq_rank, Color};

pub const PIECE_MG: [i32; 6] = [95, 325, 340, 495, 965, 0];
pub const PIECE_EG: [i32; 6] = [105, 305, 325, 520, 960, 0];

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

const ATTACK_UNITS: [i32; 6] = [0, 2, 2, 3, 5, 0];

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
fn pst_idx(c: Color, sq: u8) -> usize {
    match c {
        Color::White => (sq ^ 56) as usize,
        Color::Black => sq as usize,
    }
}

pub fn game_phase(board: &Board) -> i32 {
    let mut phase = 0i32;
    for c in 0..2 {
        phase += board.pieces[c][1].count_ones() as i32;
        phase += board.pieces[c][2].count_ones() as i32;
        phase += 2 * board.pieces[c][3].count_ones() as i32;
        phase += 4 * board.pieces[c][4].count_ones() as i32;
    }
    phase.min(24)
}

pub fn material_cp_for(board: &Board, side: Color) -> i32 {
    const STD: [i32; 6] = [100, 320, 330, 500, 900, 0];
    let mut w = 0i32;
    let mut b = 0i32;
    for pt in 0..5 {
        w += STD[pt] * board.pieces[0][pt].count_ones() as i32;
        b += STD[pt] * board.pieces[1][pt].count_ones() as i32;
    }
    match side {
        Color::White => w - b,
        Color::Black => b - w,
    }
}

#[inline(always)]
fn all_pawn_attacks(pawns: u64, c: Color) -> u64 {
    match c {
        Color::White => ((pawns & !FILES[0]) << 7) | ((pawns & !FILES[7]) << 9),
        Color::Black => ((pawns & !FILES[0]) >> 9) | ((pawns & !FILES[7]) >> 7),
    }
}

pub fn evaluate(board: &Board) -> i32 {
    let t = tables();
    let phase = game_phase(board);
    let mut mg = [0i32; 2];
    let mut eg = [0i32; 2];

    let pawn_att = [
        all_pawn_attacks(board.pieces[0][0], Color::White),
        all_pawn_attacks(board.pieces[1][0], Color::Black),
    ];

    let all_pawns = board.pieces[0][0] | board.pieces[1][0];
    let ksq = [board.king_sq(Color::White), board.king_sq(Color::Black)];

    // Base material + PST + piece features + king attackers
    let mut kz_units = [0i32; 2];
    let mut kz_attackers = [0i32; 2];

    for ci in 0..2 {
        let c = if ci == 0 { Color::White } else { Color::Black };
        let opp = 1 - ci;
        let opp_c = c.flip();
        let our_occ = board.occ[ci];
        let their_pawns = board.pieces[opp][0];
        let our_pawns = board.pieces[ci][0];
        let opp_pawn_att = pawn_att[opp];
        let opp_kz = t.king_zone[opp][ksq[opp] as usize];

        // Pawns
        let mut pawns = our_pawns;
        while pawns != 0 {
            let sq = pop_lsb(&mut pawns);
            let pi = pst_idx(c, sq);
            mg[ci] += PIECE_MG[0] + PST_PAWN_MG[pi];
            eg[ci] += PIECE_EG[0] + PST_PAWN_EG[pi];

            let f = sq_file(sq) as usize;
            let r = rel_rank(c, sq);

            // Doubled pawn
            let same_file_ahead = match c {
                Color::White => {
                    let mut mask = 0u64;
                    for rr in (sq_rank(sq) + 1)..8 {
                        mask |= RANKS[rr as usize];
                    }
                    FILES[f] & mask
                }
                Color::Black => {
                    let mut mask = 0u64;
                    for rr in 0..sq_rank(sq) {
                        mask |= RANKS[rr as usize];
                    }
                    FILES[f] & mask
                }
            };
            if (our_pawns & same_file_ahead) != 0 {
                mg[ci] -= 12;
                eg[ci] -= 18;
            }

            // Isolated pawn
            let is_isolated = (our_pawns & t.adj_files[f]) == 0;
            if is_isolated {
                mg[ci] -= 14;
                eg[ci] -= 18;
            } else {
                // Backward pawn: no friendly pawn behind or beside on adj_files, and stop square controlled by enemy pawn
                let stop_sq = match c {
                    Color::White => sq + 8,
                    Color::Black => sq - 8,
                };
                if (opp_pawn_att & (1u64 << stop_sq)) != 0 {
                    let mut support_ranks = 0u64;
                    for rr in 0..=sq_rank(sq) {
                        let actual_r = match c {
                            Color::White => rr,
                            Color::Black => 7 - rr,
                        };
                        support_ranks |= RANKS[actual_r as usize];
                    }
                    if (our_pawns & t.adj_files[f] & support_ranks) == 0 {
                        mg[ci] -= 10;
                        eg[ci] -= 12;
                    }
                }
            }

            // Passed pawn
            if (their_pawns & t.passed_mask[ci][sq as usize]) == 0 {
                const PASS_MG: [i32; 8] = [0, 5, 10, 18, 36, 65, 110, 0];
                const PASS_EG: [i32; 8] = [0, 12, 22, 40, 72, 125, 195, 0];
                let mut pm = PASS_MG[r as usize];
                let mut pe = PASS_EG[r as usize];

                // Protected / connected passer
                if (pawn_att[ci] & (1u64 << sq)) != 0 {
                    pm += 12;
                    pe += 20;
                }
                // Blocked by enemy piece on stop square
                let stop_sq = match c {
                    Color::White => sq + 8,
                    Color::Black => sq - 8,
                };
                if (board.occ[opp] & (1u64 << stop_sq)) != 0 {
                    pm -= 10;
                    pe -= 20;
                }
                // King proximity in endgame
                let our_k_dist = chebyshev_dist(ksq[ci], stop_sq);
                let their_k_dist = chebyshev_dist(ksq[opp], stop_sq);
                pe += (their_k_dist - our_k_dist) * (r as i32 * 3);

                mg[ci] += pm;
                eg[ci] += pe;
            }
        }

        // Central pawn control bonus
        let center4 = (FILE_D | FILE_E) & (RANKS[3] | RANKS[4]);
        let ext_center = (FILE_C | FILE_D | FILE_E | FILE_F) & (RANKS[2] | RANKS[3] | RANKS[4] | RANKS[5]);
        mg[ci] += 14 * (our_pawns & center4).count_ones() as i32;
        mg[ci] += 7 * (pawn_att[ci] & center4).count_ones() as i32;
        mg[ci] += 4 * (our_pawns & ext_center).count_ones() as i32;

        // Knights
        let mut knights = board.pieces[ci][1];
        while knights != 0 {
            let sq = pop_lsb(&mut knights);
            let pi = pst_idx(c, sq);
            mg[ci] += PIECE_MG[1] + PST_KNIGHT_MG[pi];
            eg[ci] += PIECE_EG[1] + PST_KNIGHT_EG[pi];

            let att = knight_attacks(sq) & !our_occ;
            let safe_mob = (att & !opp_pawn_att).count_ones() as i32;
            mg[ci] += safe_mob * 4;
            eg[ci] += safe_mob * 4;

            if (att & opp_kz) != 0 {
                kz_attackers[ci] += 1;
                kz_units[ci] += ATTACK_UNITS[1];
            }

            // Knight outpost (ranks 4..6, pawn-supported, no enemy pawn can attack it)
            let r = rel_rank(c, sq);
            let f = sq_file(sq) as usize;
            if (3..=5).contains(&r) && (pawn_att[ci] & (1u64 << sq)) != 0 {
                let enemy_ahead_adj = their_pawns & t.passed_mask[ci][sq as usize] & t.adj_files[f];
                if enemy_ahead_adj == 0 {
                    mg[ci] += 26;
                    eg[ci] += 16;
                }
            }
        }

        // Bishops
        let bishops_bb = board.pieces[ci][2];
        if bishops_bb.count_ones() >= 2 {
            mg[ci] += 32;
            eg[ci] += 48;
        }
        let mut bishops = bishops_bb;
        while bishops != 0 {
            let sq = pop_lsb(&mut bishops);
            let pi = pst_idx(c, sq);
            mg[ci] += PIECE_MG[2] + PST_BISHOP_MG[pi];
            eg[ci] += PIECE_EG[2] + PST_BISHOP_EG[pi];

            let att = bishop_attacks(sq, board.all_occ) & !our_occ;
            let safe_mob = (att & !opp_pawn_att).count_ones() as i32;
            mg[ci] += safe_mob * 4;
            eg[ci] += safe_mob * 5;

            if (att & opp_kz) != 0 {
                kz_attackers[ci] += 1;
                kz_units[ci] += ATTACK_UNITS[2];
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
            let pi = pst_idx(c, sq);
            mg[ci] += PIECE_MG[3] + PST_ROOK_MG[pi];
            eg[ci] += PIECE_EG[3] + PST_ROOK_EG[pi];

            let att = rook_attacks(sq, board.all_occ) & !our_occ;
            let safe_mob = (att & !opp_pawn_att).count_ones() as i32;
            mg[ci] += safe_mob * 2;
            eg[ci] += safe_mob * 4;

            if (att & opp_kz) != 0 {
                kz_attackers[ci] += 1;
                kz_units[ci] += ATTACK_UNITS[3];
            }

            let f = sq_file(sq) as usize;
            if (all_pawns & FILES[f]) == 0 {
                mg[ci] += 24;
                eg[ci] += 14;
            } else if (our_pawns & FILES[f]) == 0 {
                mg[ci] += 12;
                eg[ci] += 8;
            }

            if rel_rank(c, sq) == 6 {
                mg[ci] += 20;
                eg[ci] += 30;
            }
        }
        // Connected rooks
        if r_cnt >= 2 {
            let a = rook_sqs[0];
            let b = rook_sqs[1];
            if (sq_rank(a) == sq_rank(b) || sq_file(a) == sq_file(b))
                && (t.between[a as usize][b as usize] & board.all_occ) == 0
            {
                mg[ci] += 12;
                eg[ci] += 10;
            }
        }

        // Queens
        let mut queens = board.pieces[ci][4];
        while queens != 0 {
            let sq = pop_lsb(&mut queens);
            let pi = pst_idx(c, sq);
            mg[ci] += PIECE_MG[4] + PST_QUEEN_MG[pi];
            eg[ci] += PIECE_EG[4] + PST_QUEEN_EG[pi];

            let att = (bishop_attacks(sq, board.all_occ) | rook_attacks(sq, board.all_occ)) & !our_occ;
            let safe_mob = (att & !opp_pawn_att).count_ones() as i32;
            mg[ci] += safe_mob;
            eg[ci] += safe_mob * 2;

            if (att & opp_kz) != 0 {
                kz_attackers[ci] += 1;
                kz_units[ci] += ATTACK_UNITS[4];
            }

            // Early queen exposure penalty
            let home_rank = if ci == 0 { RANKS[0] } else { RANKS[7] };
            let minors = board.pieces[ci][1] | board.pieces[ci][2];
            let undeveloped = (minors & home_rank).count_ones();
            if rel_rank(c, sq) >= 2 && undeveloped >= 2 {
                mg[ci] -= 18;
            }
        }

        // Undeveloped minor penalty in opening
        let home_rank = if ci == 0 { RANKS[0] } else { RANKS[7] };
        let minors = board.pieces[ci][1] | board.pieces[ci][2];
        let undeveloped_minors = (minors & home_rank).count_ones() as i32;
        mg[ci] -= undeveloped_minors * 10;

        // King PST
        let k_pi = pst_idx(c, ksq[ci]);
        mg[ci] += PST_KING_MG[k_pi];
        eg[ci] += PST_KING_EG[k_pi];

        // King safety: pawn shield & open files near king
        let kf = sq_file(ksq[ci]) as usize;
        let kr = rel_rank(c, ksq[ci]);
        let has_queens = board.pieces[opp][4] != 0;
        if has_queens {
            // Uncastled king penalty in center
            if (3..=4).contains(&kf) && kr == 0 {
                let rights_mask = if ci == 0 { 3 } else { 12 };
                if (board.castling & rights_mask) == 0 {
                    mg[ci] -= 32;
                } else {
                    mg[ci] -= 14;
                }
            }
            // Pawn shield when castled on wing
            if kf <= 2 || kf >= 5 {
                let shield_r1 = if ci == 0 { RANKS[1] } else { RANKS[6] };
                let shield_r2 = if ci == 0 { RANKS[2] } else { RANKS[5] };
                let start_f = kf.saturating_sub(1);
                let end_f = (kf + 1).min(7);
                for ff in start_f..=end_f {
                    let f_mask = FILES[ff];
                    if (our_pawns & f_mask & shield_r1) != 0 {
                        mg[ci] += 14;
                    } else if (our_pawns & f_mask & shield_r2) != 0 {
                        mg[ci] += 7;
                    } else {
                        mg[ci] -= 14;
                    }
                    if (all_pawns & f_mask) == 0 {
                        mg[ci] -= 22;
                    } else if (our_pawns & f_mask) == 0 {
                        mg[ci] -= 12;
                    }
                }
            }

            // Pawn storm against enemy castled king
            let okf = sq_file(ksq[opp]) as usize;
            if okf <= 2 || okf >= 5 {
                let storm_ranks = match c {
                    Color::White => RANKS[3] | RANKS[4] | RANKS[5],
                    Color::Black => RANKS[4] | RANKS[3] | RANKS[2],
                };
                let sf0 = okf.saturating_sub(1);
                let sf1 = (okf + 1).min(7);
                for ff in sf0..=sf1 {
                    if (our_pawns & FILES[ff] & storm_ranks) != 0 {
                        mg[ci] += 10;
                    }
                }
            }
        }

        // Tactical awareness: pieces attacked by cheaper enemy pieces or undefended
        let their_minor_att = {
            let mut m = 0u64;
            let mut bb = board.pieces[opp][1];
            while bb != 0 {
                m |= knight_attacks(pop_lsb(&mut bb));
            }
            let mut b2 = board.pieces[opp][2];
            while b2 != 0 {
                m |= bishop_attacks(pop_lsb(&mut b2), board.all_occ);
            }
            m
        };
        // Own pieces attacked by enemy pawn
        let non_pawn = board.pieces[ci][1] | board.pieces[ci][2] | board.pieces[ci][3] | board.pieces[ci][4];
        let hit_by_pawn = non_pawn & opp_pawn_att;
        if hit_by_pawn != 0 {
            let pen = hit_by_pawn.count_ones() as i32 * 22;
            mg[ci] -= pen;
            eg[ci] -= pen;
        }
        // Rooks/Queens attacked by enemy minor
        let heavy = board.pieces[ci][3] | board.pieces[ci][4];
        let hit_by_minor = heavy & their_minor_att;
        if hit_by_minor != 0 {
            let pen = hit_by_minor.count_ones() as i32 * 18;
            mg[ci] -= pen;
            eg[ci] -= pen;
        }
        // Hanging pieces (undefended by our pawns/king and attacked by enemy)
        let our_pawn_or_king_def = pawn_att[ci] | king_attacks(ksq[ci]);
        let mut chk = non_pawn & !our_pawn_or_king_def;
        while chk != 0 {
            let sq = pop_lsb(&mut chk);
            if board.is_square_attacked(sq, opp_c) {
                // Verify if any piece defends it
                let our_def = board.attackers_to(sq, board.all_occ) & board.occ[ci];
                if our_def == 0 {
                    mg[ci] -= 28;
                    eg[ci] -= 24;
                }
            }
        }
    }

    // Apply super-linear king-zone attack danger (evaluated for attacker `ci` against defender `1-ci`)
    for ci in 0..2 {
        let opp = 1 - ci;
        if kz_attackers[ci] >= 2 && board.pieces[ci][4] != 0 {
            let danger = (kz_units[ci] * kz_units[ci] / 2).min(240);
            mg[ci] += danger;
            eg[ci] += danger / 4;
        } else if kz_attackers[ci] == 1 {
            mg[ci] += kz_units[ci] * 3;
        }
        let _ = opp;
    }

    // Endgame & Conversion discipline
    let mat_w_minus_b = material_cp_for(board, Color::White);
    for ci in 0..2 {
        let opp = 1 - ci;
        let edge = if ci == 0 { mat_w_minus_b } else { -mat_w_minus_b };
        if edge >= 200 {
            // Trade pieces / keep pawns bonus
            let opp_non_pawn = (board.occ[opp] & !board.pieces[opp][0] & !board.pieces[opp][5]).count_ones() as i32;
            let our_pawn_cnt = board.pieces[ci][0].count_ones() as i32;
            eg[ci] += (7 - opp_non_pawn.min(7)) * 10 + our_pawn_cnt * 6;

            // Mop-up bonus when opponent has very few pieces left
            if opp_non_pawn <= 2 || phase <= 6 {
                let cm = center_manhattan(ksq[opp]);
                let kdist = chebyshev_dist(ksq[ci], ksq[opp]);
                eg[ci] += cm * 14 + (14 - kdist) * 6;
            }
        }
    }

    let mg_score = mg[0] - mg[1];
    let eg_score = eg[0] - eg[1];
    let score = (mg_score * phase + eg_score * (24 - phase)) / 24;

    // Tempo bonus for side to move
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
    let king_safety_them = if phase >= 8 && (3..=4).contains(&kf_them) && rel_rank(them, ksq_them) == 0 {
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
