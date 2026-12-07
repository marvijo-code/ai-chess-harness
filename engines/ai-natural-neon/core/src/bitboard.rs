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

#[derive(Copy, Clone)]
pub struct MagicEntry {
    pub mask: u64,
    pub magic: u64,
    pub shift: u32,
    pub offset: u32,
}

const ROOK_MAGICS: [u64; 64] = [
    0x0180008028D34000,
    0x2040002000100044,
    0x0200208200400810,
    0x7100080500201001,
    0x0A00200810020004,
    0x8100080204000100,
    0x3580008022000100,
    0x008006450004A080,
    0x00C0800020400090,
    0x9000401000402002,
    0x0160801000200080,
    0x0003001001002008,
    0x0000800400080080,
    0x0000800400800200,
    0x2141010002000401,
    0x120500044600A900,
    0x0000208000804000,
    0x0000808020004013,
    0x00A0008020100080,
    0x00B0004008004400,
    0x4006020008211084,
    0x3000808004000200,
    0x40A0040090084102,
    0x0420020014806504,
    0x8000400580017080,
    0x4040200080400080,
    0x1400100480200480,
    0x0005220200108940,
    0x0023000500080010,
    0x800A008080020400,
    0x0401002100020084,
    0x1004210200144484,
    0x0800400028800082,
    0x021A200641401001,
    0x084280A003801000,
    0x0200100101002008,
    0x9001000801001004,
    0x1001002803000400,
    0x0104100104000208,
    0x8000008842001914,
    0x8000800040008020,
    0x1A30144020004008,
    0x0010002804002000,
    0x1008001000808008,
    0x2029001008010004,
    0x0002000409020010,
    0x0090420108040010,
    0x0058810080420004,
    0x0420402102008200,
    0x0010004000200840,
    0x8011408020120600,
    0x7800480010008280,
    0x2248000C004200C0,
    0x0002000811040200,
    0x000008100A990400,
    0x1000240900964200,
    0x8880470010208001,
    0x0001001200802042,
    0x4004200010084101,
    0x0400200409001001,
    0x0622010490200802,
    0x140100084204006D,
    0x0028080090010204,
    0x1022044100803402,
];

const BISHOP_MAGICS: [u64; 64] = [
    0x401020280244C448,
    0x04024801010E0010,
    0x0021012400804100,
    0x00281A01A0280280,
    0x0184042020000100,
    0x04064120202A4400,
    0x0020840402400002,
    0x6104802802100404,
    0x002040080200C200,
    0x0020106401006201,
    0x0004490604010000,
    0x0E01482084200100,
    0x4140060A10020080,
    0x0000482804100000,
    0x04000200900411C2,
    0x8829310888010800,
    0x0022001020025080,
    0x081004040400D400,
    0x000401080E240010,
    0x3004000806A8A411,
    0x0004050201210180,
    0x0202000090442024,
    0x180A108080B02808,
    0x00030000240202A1,
    0x1130070108081009,
    0x0002500082440809,
    0x402A010042240400,
    0x8884004008081100,
    0xD100840204802000,
    0x0008004002005E00,
    0x2040810002011000,
    0x8004030008212702,
    0x8008603002182A00,
    0x0012101000030200,
    0x8704403000020400,
    0x0020400820120200,
    0x8024010400020082,
    0x0120004082410091,
    0x0010008220008200,
    0x000829002A084208,
    0x0018080884408800,
    0x0184008888400420,
    0x04010C03C8000400,
    0x4440414208000082,
    0x200040010A00A101,
    0x0008100081A00204,
    0x8052161222004C18,
    0x0002044048800A00,
    0x000400840521090C,
    0x0600C60205200002,
    0x00105100809000A0,
    0x00B0004084110000,
    0x2000001002021800,
    0x0102040408021004,
    0x2788A05414005800,
    0x0020380881004055,
    0xB406020080880908,
    0x0001090108020208,
    0x000508A103A0B000,
    0x0103E00041208840,
    0x0802002146208200,
    0x4890481072900101,
    0x0023104410244044,
    0x0220049420434200,
];

pub struct AttackTables {
    pub knight: [u64; 64],
    pub king: [u64; 64],
    pub pawn: [[u64; 64]; 2],
    pub rook_entries: [MagicEntry; 64],
    pub bishop_entries: [MagicEntry; 64],
    pub rook_table: Vec<u64>,
    pub bishop_table: Vec<u64>,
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

pub fn init() {
    let _ = tables();
}

pub fn ray_attacks(sq: usize, occ: u64, dr: i32, df: i32) -> u64 {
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

pub fn slow_rook_attacks(sq: usize, occ: u64) -> u64 {
    ray_attacks(sq, occ, 1, 0)
        | ray_attacks(sq, occ, -1, 0)
        | ray_attacks(sq, occ, 0, 1)
        | ray_attacks(sq, occ, 0, -1)
}

pub fn slow_bishop_attacks(sq: usize, occ: u64) -> u64 {
    ray_attacks(sq, occ, 1, 1)
        | ray_attacks(sq, occ, 1, -1)
        | ray_attacks(sq, occ, -1, 1)
        | ray_attacks(sq, occ, -1, -1)
}

fn rook_mask(sq: usize) -> u64 {
    let r = (sq >> 3) as i32;
    let f = (sq & 7) as i32;
    let mut m = 0u64;
    for rr in (r + 1)..7 {
        m |= 1u64 << ((rr << 3) | f);
    }
    for rr in 1..r {
        m |= 1u64 << ((rr << 3) | f);
    }
    for ff in (f + 1)..7 {
        m |= 1u64 << ((r << 3) | ff);
    }
    for ff in 1..f {
        m |= 1u64 << ((r << 3) | ff);
    }
    m
}

fn bishop_mask(sq: usize) -> u64 {
    let r = (sq >> 3) as i32;
    let f = (sq & 7) as i32;
    let mut m = 0u64;
    for (dr, df) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let mut cr = r + dr;
        let mut cf = f + df;
        while cr > 0 && cr < 7 && cf > 0 && cf < 7 {
            m |= 1u64 << ((cr << 3) | cf);
            cr += dr;
            cf += df;
        }
    }
    m
}

fn init_tables() -> AttackTables {
    let mut knight = [0u64; 64];
    let mut king = [0u64; 64];
    let mut pawn = [[0u64; 64]; 2];
    let mut between = [[0u64; 64]; 64];
    let mut line = [[0u64; 64]; 64];
    let mut adj_files = [0u64; 8];
    let mut passed_mask = [[0u64; 64]; 2];
    let mut king_zone = [[0u64; 64]; 2];

    let empty_entry = MagicEntry {
        mask: 0,
        magic: 0,
        shift: 0,
        offset: 0,
    };
    let mut rook_entries = [empty_entry; 64];
    let mut bishop_entries = [empty_entry; 64];
    let mut rook_table = vec![0u64; 102_400];
    let mut bishop_table = vec![0u64; 5_248];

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

    let mut r_off = 0usize;
    let mut b_off = 0usize;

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

        // Plain Magic Bitboard init for rook
        let r_mask = rook_mask(sq);
        let r_bits = r_mask.count_ones();
        let r_shift = 64 - r_bits;
        let r_magic = ROOK_MAGICS[sq];
        let r_n = 1usize << r_bits;
        rook_entries[sq] = MagicEntry {
            mask: r_mask,
            magic: r_magic,
            shift: r_shift,
            offset: r_off as u32,
        };
        let mut sub = 0u64;
        for _ in 0..r_n {
            let idx = (sub.wrapping_mul(r_magic) >> r_shift) as usize;
            rook_table[r_off + idx] = slow_rook_attacks(sq, sub);
            sub = sub.wrapping_sub(r_mask) & r_mask;
        }
        r_off += r_n;

        // Plain Magic Bitboard init for bishop
        let b_mask = bishop_mask(sq);
        let b_bits = b_mask.count_ones();
        let b_shift = 64 - b_bits;
        let b_magic = BISHOP_MAGICS[sq];
        let b_n = 1usize << b_bits;
        bishop_entries[sq] = MagicEntry {
            mask: b_mask,
            magic: b_magic,
            shift: b_shift,
            offset: b_off as u32,
        };
        let mut bsub = 0u64;
        for _ in 0..b_n {
            let idx = (bsub.wrapping_mul(b_magic) >> b_shift) as usize;
            bishop_table[b_off + idx] = slow_bishop_attacks(sq, bsub);
            bsub = bsub.wrapping_sub(b_mask) & b_mask;
        }
        b_off += b_n;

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

    debug_assert_eq!(r_off, 102_400);
    debug_assert_eq!(b_off, 5_248);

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
        rook_entries,
        bishop_entries,
        rook_table,
        bishop_table,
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
    let e = &t.rook_entries[sq as usize];
    let idx = ((occ & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
    t.rook_table[e.offset as usize + idx]
}

#[inline(always)]
pub fn bishop_attacks(sq: u8, occ: u64) -> u64 {
    let t = tables();
    let e = &t.bishop_entries[sq as usize];
    let idx = ((occ & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
    t.bishop_table[e.offset as usize + idx]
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
