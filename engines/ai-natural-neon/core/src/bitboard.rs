use std::sync::OnceLock;

use crate::types::{sq_file, sq_rank, Color};

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_B: u64 = FILE_A << 1;
pub const FILE_C: u64 = FILE_A << 2;
pub const FILE_D: u64 = FILE_A << 3;
pub const FILE_E: u64 = FILE_A << 4;
pub const FILE_F: u64 = FILE_A << 5;
pub const FILE_G: u64 = FILE_A << 6;
pub const FILE_H: u64 = FILE_A << 7;

pub const RANK_1: u64 = 0x0000_0000_0000_00FF;
pub const RANK_2: u64 = RANK_1 << 8;
pub const RANK_3: u64 = RANK_1 << 16;
pub const RANK_4: u64 = RANK_1 << 24;
pub const RANK_5: u64 = RANK_1 << 32;
pub const RANK_6: u64 = RANK_1 << 40;
pub const RANK_7: u64 = RANK_1 << 48;
pub const RANK_8: u64 = RANK_1 << 56;

pub const FILES: [u64; 8] = [
    FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H,
];
pub const RANKS: [u64; 8] = [
    RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8,
];

pub struct AttackTables {
    pub knight: [u64; 64],
    pub king: [u64; 64],
    pub pawn: [[u64; 64]; 2],
    pub rank_attacks: [[u64; 64]; 64],
    pub file_attacks: [[u64; 64]; 64],
    pub diag_attacks: [[u64; 64]; 64],
    pub anti_attacks: [[u64; 64]; 64],
    pub diag_inner_mask: [u64; 64],
    pub anti_inner_mask: [u64; 64],
    pub between: [[u64; 64]; 64],
    pub line: [[u64; 64]; 64],
    pub adj_files: [u64; 8],
    pub passed_mask: [[u64; 64]; 2],
    pub king_zone: [[u64; 64]; 2],
}

static TABLES: OnceLock<AttackTables> = OnceLock::new();

#[inline(always)]
pub fn tables() -> &'static AttackTables {
    TABLES.get_or_init(init_tables)
}

fn ray_attacks(sq: usize, occ: u64, dr: i32, df: i32) -> u64 {
    let mut bb = 0u64;
    let mut r = (sq as i32) >> 3;
    let mut f = (sq as i32) & 7;
    loop {
        r += dr;
        f += df;
        if !(0..8).contains(&r) || !(0..8).contains(&f) {
            break;
        }
        let bit = 1u64 << ((r << 3) | f);
        bb |= bit;
        if (occ & bit) != 0 {
            break;
        }
    }
    bb
}

fn init_tables() -> AttackTables {
    let mut knight = [0u64; 64];
    let mut king = [0u64; 64];
    let mut pawn = [[0u64; 64]; 2];
    let mut rank_attacks = [[0u64; 64]; 64];
    let mut file_attacks = [[0u64; 64]; 64];
    let mut diag_attacks = [[0u64; 64]; 64];
    let mut anti_attacks = [[0u64; 64]; 64];
    let mut diag_inner_mask = [0u64; 64];
    let mut anti_inner_mask = [0u64; 64];
    let mut between = [[0u64; 64]; 64];
    let mut line = [[0u64; 64]; 64];
    let mut adj_files = [0u64; 8];
    let mut passed_mask = [[0u64; 64]; 2];
    let mut king_zone = [[0u64; 64]; 2];

    for f in 0..8 {
        if f > 0 {
            adj_files[f] |= FILES[f - 1];
        }
        if f < 7 {
            adj_files[f] |= FILES[f + 1];
        }
    }

    let knight_deltas = [
        (-2, -1),
        (-2, 1),
        (-1, -2),
        (-1, 2),
        (1, -2),
        (1, 2),
        (2, -1),
        (2, 1),
    ];

    for sq in 0..64 {
        let r = (sq >> 3) as i32;
        let f = (sq & 7) as i32;

        for &(dr, df) in &knight_deltas {
            let nr = r + dr;
            let nf = f + df;
            if (0..8).contains(&nr) && (0..8).contains(&nf) {
                knight[sq] |= 1u64 << ((nr << 3) | nf);
            }
        }

        for dr in -1..=1 {
            for df in -1..=1 {
                if dr == 0 && df == 0 {
                    continue;
                }
                let nr = r + dr;
                let nf = f + df;
                if (0..8).contains(&nr) && (0..8).contains(&nf) {
                    king[sq] |= 1u64 << ((nr << 3) | nf);
                }
            }
        }

        if r + 1 < 8 {
            if f > 0 {
                pawn[0][sq] |= 1u64 << (((r + 1) << 3) | (f - 1));
            }
            if f + 1 < 8 {
                pawn[0][sq] |= 1u64 << (((r + 1) << 3) | (f + 1));
            }
        }
        if r - 1 >= 0 {
            if f > 0 {
                pawn[1][sq] |= 1u64 << (((r - 1) << 3) | (f - 1));
            }
            if f + 1 < 8 {
                pawn[1][sq] |= 1u64 << (((r - 1) << 3) | (f + 1));
            }
        }

        // Rank attacks
        let rank_base = (r as usize) << 3;
        for occ6 in 0..64 {
            let occ = (occ6 as u64) << (rank_base + 1);
            rank_attacks[sq][occ6] = ray_attacks(sq, occ, 0, 1) | ray_attacks(sq, occ, 0, -1);
        }

        // File attacks
        for occ6 in 0..64 {
            let mut occ = 0u64;
            for rr in 1..=6 {
                if ((occ6 >> (6 - rr)) & 1) != 0 {
                    occ |= 1u64 << ((rr << 3) | (f as usize));
                }
            }
            file_attacks[sq][occ6] = ray_attacks(sq, occ, 1, 0) | ray_attacks(sq, occ, -1, 0);
        }

        // Diagonal (r - f = const)
        let mut diag_squares = Vec::new();
        for ff in 0..8i32 {
            let rr = r - f + ff;
            if (0..8).contains(&rr) {
                let s = ((rr << 3) | ff) as usize;
                diag_squares.push((ff as usize, s));
                if (1..=6).contains(&ff) {
                    diag_inner_mask[sq] |= 1u64 << s;
                }
            }
        }
        for occ6 in 0..64 {
            let mut occ = 0u64;
            for &(ff, s) in &diag_squares {
                if (1..=6).contains(&ff) && ((occ6 >> (ff - 1)) & 1) != 0 {
                    occ |= 1u64 << s;
                }
            }
            diag_attacks[sq][occ6] = ray_attacks(sq, occ, 1, 1) | ray_attacks(sq, occ, -1, -1);
        }

        // Anti-diagonal (r + f = const)
        let mut anti_squares = Vec::new();
        for ff in 0..8i32 {
            let rr = r + f - ff;
            if (0..8).contains(&rr) {
                let s = ((rr << 3) | ff) as usize;
                anti_squares.push((ff as usize, s));
                if (1..=6).contains(&ff) {
                    anti_inner_mask[sq] |= 1u64 << s;
                }
            }
        }
        for occ6 in 0..64 {
            let mut occ = 0u64;
            for &(ff, s) in &anti_squares {
                if (1..=6).contains(&ff) && ((occ6 >> (ff - 1)) & 1) != 0 {
                    occ |= 1u64 << s;
                }
            }
            anti_attacks[sq][occ6] = ray_attacks(sq, occ, 1, -1) | ray_attacks(sq, occ, -1, 1);
        }

        // Passed pawn masks (ahead on same + adjacent files)
        let file_span = FILES[f as usize] | adj_files[f as usize];
        let mut w_ahead = 0u64;
        for rr in (r + 1)..8 {
            w_ahead |= RANKS[rr as usize];
        }
        let mut b_ahead = 0u64;
        for rr in 0..r {
            b_ahead |= RANKS[rr as usize];
        }
        passed_mask[0][sq] = file_span & w_ahead;
        passed_mask[1][sq] = file_span & b_ahead;

        // King zone (king + ring + 1 extra rank forward)
        let k_ring = king[sq] | (1u64 << sq);
        king_zone[0][sq] = k_ring | (k_ring << 8);
        king_zone[1][sq] = k_ring | (k_ring >> 8);
    }

    // Between and Line tables
    for a in 0..64 {
        let ra = (a >> 3) as i32;
        let fa = (a & 7) as i32;
        for b in 0..64 {
            if a == b {
                continue;
            }
            let rb = (b >> 3) as i32;
            let fb = (b & 7) as i32;
            let dr = (rb - ra).signum();
            let df = (fb - fa).signum();
            let aligned = ra == rb || fa == fb || (rb - ra).abs() == (fb - fa).abs();
            if aligned {
                let mut cur_r = ra + dr;
                let mut cur_f = fa + df;
                while cur_r != rb || cur_f != fb {
                    between[a][b] |= 1u64 << ((cur_r << 3) | cur_f);
                    cur_r += dr;
                    cur_f += df;
                }
                let mut l = (1u64 << a) | (1u64 << b);
                l |= ray_attacks(a, 0, dr, df) | ray_attacks(a, 0, -dr, -df);
                line[a][b] = l;
            }
        }
    }

    AttackTables {
        knight,
        king,
        pawn,
        rank_attacks,
        file_attacks,
        diag_attacks,
        anti_attacks,
        diag_inner_mask,
        anti_inner_mask,
        between,
        line,
        adj_files,
        passed_mask,
        king_zone,
    }
}

#[inline(always)]
pub fn rook_attacks(sq: u8, occ: u64) -> u64 {
    let t = tables();
    let s = sq as usize;
    let rank_occ = ((occ >> ((s & !7) + 1)) & 63) as usize;
    let occ_a = (occ >> (s & 7)) & 0x0001_0101_0101_0100;
    let file_occ = ((occ_a.wrapping_mul(0x0080_4020_1008_0400) >> 58) & 63) as usize;
    t.rank_attacks[s][rank_occ] | t.file_attacks[s][file_occ]
}

#[inline(always)]
pub fn bishop_attacks(sq: u8, occ: u64) -> u64 {
    let t = tables();
    let s = sq as usize;
    let diag_occ = (((occ & t.diag_inner_mask[s]).wrapping_mul(FILE_A)) >> 57) & 63;
    let anti_occ = (((occ & t.anti_inner_mask[s]).wrapping_mul(FILE_A)) >> 57) & 63;
    t.diag_attacks[s][diag_occ as usize] | t.anti_attacks[s][anti_occ as usize]
}

#[inline(always)]
pub fn queen_attacks(sq: u8, occ: u64) -> u64 {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

#[inline(always)]
pub fn knight_attacks(sq: u8) -> u64 {
    tables().knight[sq as usize]
}

#[inline(always)]
pub fn king_attacks(sq: u8) -> u64 {
    tables().king[sq as usize]
}

#[inline(always)]
pub fn pawn_attacks(c: Color, sq: u8) -> u64 {
    tables().pawn[c.idx()][sq as usize]
}

#[inline(always)]
pub fn pop_lsb(bb: &mut u64) -> u8 {
    let lsb = bb.trailing_zeros() as u8;
    *bb &= *bb - 1;
    lsb
}

#[inline(always)]
pub fn center_manhattan(sq: u8) -> i32 {
    let f = sq_file(sq) as i32;
    let r = sq_rank(sq) as i32;
    let df = if f < 4 { 3 - f } else { f - 4 };
    let dr = if r < 4 { 3 - r } else { r - 4 };
    df + dr
}

#[inline(always)]
pub fn chebyshev_dist(a: u8, b: u8) -> i32 {
    let df = (sq_file(a) as i32 - sq_file(b) as i32).abs();
    let dr = (sq_rank(a) as i32 - sq_rank(b) as i32).abs();
    df.max(dr)
}

#[inline(always)]
pub fn rel_rank(c: Color, sq: u8) -> u8 {
    match c {
        Color::White => sq_rank(sq),
        Color::Black => 7 - sq_rank(sq),
    }
}

