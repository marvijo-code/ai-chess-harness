//! Attack tables. Sliding pieces use magic multiplication, so no CPU feature
//! beyond plain x86-64 is needed.

use crate::magics::{BISHOP_MAGICS, ROOK_MAGICS};

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_H: u64 = FILE_A << 7;
pub const RANK_1: u64 = 0xFF;

const TABLE_SIZE: usize = 102_400 + 5_248;
const ROOK_DIRS: [(i32, i32); 4] = [(0, 1), (0, -1), (1, 0), (-1, 0)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

#[derive(Clone, Copy)]
struct Magic {
    mask: u64,
    magic: u64,
    offset: u32,
    shift: u32,
}

struct Tables {
    rook: [Magic; 64],
    bishop: [Magic; 64],
    slide: [u64; TABLE_SIZE],
    knight: [u64; 64],
    king: [u64; 64],
    pawn: [[u64; 64]; 2],
    between: [[u64; 64]; 64],
    line: [[u64; 64]; 64],
}

const EMPTY: Magic = Magic { mask: 0, magic: 0, offset: 0, shift: 0 };

static mut TABLES: Tables = Tables {
    rook: [EMPTY; 64],
    bishop: [EMPTY; 64],
    slide: [0; TABLE_SIZE],
    knight: [0; 64],
    king: [0; 64],
    pawn: [[0; 64]; 2],
    between: [[0; 64]; 64],
    line: [[0; 64]; 64],
};

/// Written once by `init` before any other thread exists, read-only after.
#[inline(always)]
fn t() -> &'static Tables {
    unsafe { &*std::ptr::addr_of!(TABLES) }
}

fn ray_attacks(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
    let mut out = 0;
    for &(df, dr) in dirs {
        let (mut f, mut r) = ((sq & 7) as i32 + df, (sq >> 3) as i32 + dr);
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let bit = 1u64 << (r * 8 + f);
            out |= bit;
            if occ & bit != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    out
}

/// Squares whose occupancy matters: the rays without their last square.
fn relevant_mask(sq: usize, dirs: &[(i32, i32)]) -> u64 {
    let mut out = 0;
    for &(df, dr) in dirs {
        let (mut f, mut r) = ((sq & 7) as i32 + df, (sq >> 3) as i32 + dr);
        while (0..8).contains(&(f + df)) && (0..8).contains(&(r + dr)) {
            out |= 1u64 << (r * 8 + f);
            f += df;
            r += dr;
        }
    }
    out
}

fn steps(sq: usize, list: &[(i32, i32)]) -> u64 {
    let mut out = 0;
    for &(df, dr) in list {
        let (f, r) = ((sq & 7) as i32 + df, (sq >> 3) as i32 + dr);
        if (0..8).contains(&f) && (0..8).contains(&r) {
            out |= 1u64 << (r * 8 + f);
        }
    }
    out
}

pub fn init() {
    let tables = unsafe { &mut *std::ptr::addr_of_mut!(TABLES) };
    let mut offset = 0usize;
    for rook in [true, false] {
        let (dirs, magics) = if rook { (&ROOK_DIRS, &ROOK_MAGICS) } else { (&BISHOP_DIRS, &BISHOP_MAGICS) };
        for sq in 0..64 {
            let mask = relevant_mask(sq, dirs);
            let m = Magic { mask, magic: magics[sq], offset: offset as u32, shift: 64 - mask.count_ones() };
            let mut sub = 0u64;
            loop {
                let idx = (sub.wrapping_mul(m.magic) >> m.shift) as usize;
                tables.slide[offset + idx] = ray_attacks(sq, sub, dirs);
                sub = sub.wrapping_sub(mask) & mask;
                if sub == 0 {
                    break;
                }
            }
            offset += 1 << mask.count_ones();
            if rook {
                tables.rook[sq] = m;
            } else {
                tables.bishop[sq] = m;
            }
        }
    }
    for sq in 0..64 {
        tables.knight[sq] = steps(sq, &[(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]);
        tables.king[sq] = steps(sq, &[(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]);
        tables.pawn[0][sq] = steps(sq, &[(-1, 1), (1, 1)]);
        tables.pawn[1][sq] = steps(sq, &[(-1, -1), (1, -1)]);
        for dir in ROOK_DIRS.iter().chain(&BISHOP_DIRS) {
            let back = (-dir.0, -dir.1);
            let full = ray_attacks(sq, 0, &[*dir]) | ray_attacks(sq, 0, &[back]) | 1 << sq;
            let mut ray = ray_attacks(sq, 0, &[*dir]);
            while ray != 0 {
                let to = pop(&mut ray);
                tables.line[sq][to] = full;
                tables.between[sq][to] =
                    ray_attacks(sq, 1 << to, &[*dir]) & ray_attacks(to, 1 << sq, &[back]);
            }
        }
    }
}

#[inline(always)]
pub fn pop(bb: &mut u64) -> usize {
    let sq = bb.trailing_zeros() as usize;
    *bb &= *bb - 1;
    sq
}

#[inline(always)]
fn slide(m: &Magic, occ: u64) -> u64 {
    let idx = ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
    // Index is below offset + 2^bits by construction of the shift.
    unsafe { *t().slide.get_unchecked(m.offset as usize + idx) }
}

#[inline(always)]
pub fn rook(sq: usize, occ: u64) -> u64 {
    slide(&t().rook[sq], occ)
}
#[inline(always)]
pub fn bishop(sq: usize, occ: u64) -> u64 {
    slide(&t().bishop[sq], occ)
}
#[inline(always)]
pub fn queen(sq: usize, occ: u64) -> u64 {
    rook(sq, occ) | bishop(sq, occ)
}
#[inline(always)]
pub fn knight(sq: usize) -> u64 {
    t().knight[sq]
}
#[inline(always)]
pub fn king(sq: usize) -> u64 {
    t().king[sq]
}
#[inline(always)]
pub fn pawn(color: usize, sq: usize) -> u64 {
    t().pawn[color][sq]
}
/// Squares strictly between two aligned squares, else empty.
#[inline(always)]
pub fn between(a: usize, b: usize) -> u64 {
    t().between[a][b]
}
/// Whole board line through two aligned squares, else empty.
#[inline(always)]
pub fn line(a: usize, b: usize) -> u64 {
    t().line[a][b]
}

/// Attacks of every pawn in `pawns`.
#[inline(always)]
pub fn pawn_set(color: usize, pawns: u64) -> u64 {
    if color == 0 {
        (pawns & !FILE_A) << 7 | (pawns & !FILE_H) << 9
    } else {
        (pawns & !FILE_A) >> 9 | (pawns & !FILE_H) >> 7
    }
}
