//! Hand-written evaluation. Every term has a middlegame and an endgame value;
//! the two are mixed by the material left on the board.

use std::ops::{AddAssign, Mul, SubAssign};

use crate::attacks::{self as att, pop, FILE_A, FILE_H};
use crate::board::Board;
use crate::types::*;

#[derive(Clone, Copy, Default)]
struct S(i32, i32);

impl AddAssign for S {
    fn add_assign(&mut self, o: S) {
        self.0 += o.0;
        self.1 += o.1;
    }
}
impl SubAssign for S {
    fn sub_assign(&mut self, o: S) {
        self.0 -= o.0;
        self.1 -= o.1;
    }
}
impl Mul<i32> for S {
    type Output = S;
    fn mul(self, k: i32) -> S {
        S(self.0 * k, self.1 * k)
    }
}

const MATERIAL: [S; 6] = [S(88, 115), S(330, 320), S(350, 340), S(480, 560), S(1000, 1020), S(0, 0)];
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];
const MAX_PHASE: i32 = 24;
const TEMPO: i32 = 16;

// Square values are rank part + file part, from White's side.
const RANK_MG: [[i32; 8]; 6] = [
    [0, -4, -2, 6, 14, 30, 60, 0],
    [-32, -14, 2, 12, 20, 22, 4, -24],
    [-14, 4, 6, 6, 8, 8, -4, -14],
    [-4, -12, -12, -10, -2, 8, 16, 10],
    [-6, 2, 0, -2, -2, 6, 6, 4],
    [20, 4, -24, -48, -60, -60, -60, -60],
];
const RANK_EG: [[i32; 8]; 6] = [
    [0, -6, -6, 0, 14, 46, 90, 0],
    [-28, -14, -2, 10, 14, 8, -8, -24],
    [-10, -6, 2, 6, 6, 4, -2, -8],
    [-8, -8, -6, 0, 6, 8, 10, 8],
    [-28, -20, -4, 10, 18, 20, 16, 6],
    [-44, -18, -2, 12, 22, 26, 14, -16],
];
const FILE_MG: [[i32; 8]; 6] = [
    [-10, -2, -2, 10, 12, -4, 2, -10],
    [-20, -8, 4, 8, 8, 4, -6, -18],
    [-6, 2, 0, 0, 0, -2, 4, -6],
    [-4, -2, 4, 8, 8, 4, -2, -6],
    [-6, -2, 2, 4, 4, 2, 0, -2],
    [14, 24, 6, -18, -14, -10, 26, 16],
];
const FILE_EG: [[i32; 8]; 6] = [
    [4, 4, 0, -4, -4, 0, 4, 2],
    [-18, -6, 4, 8, 8, 4, -6, -18],
    [-6, -2, 2, 4, 4, 2, -2, -6],
    [2, 2, 2, 0, 0, -2, -2, -4],
    [-14, -4, 4, 10, 10, 4, -4, -14],
    [-20, -4, 6, 12, 12, 6, -4, -20],
];

const fn square_table() -> [[S; 64]; 6] {
    let mut out = [[S(0, 0); 64]; 6];
    let mut k = 0;
    while k < 6 {
        let mut s = 0;
        while s < 64 {
            out[k][s] = S(
                MATERIAL[k].0 + RANK_MG[k][s >> 3] + FILE_MG[k][s & 7],
                MATERIAL[k].1 + RANK_EG[k][s >> 3] + FILE_EG[k][s & 7],
            );
            s += 1;
        }
        k += 1;
    }
    out
}
static SQUARES: [[S; 64]; 6] = square_table();

/// Value per reachable square and the count that scores zero.
const MOBILITY: [(S, i32); 6] = [
    (S(0, 0), 0),
    (S(5, 5), 4),
    (S(5, 5), 6),
    (S(3, 5), 7),
    (S(2, 4), 13),
    (S(0, 0), 0),
];
const DOUBLED: S = S(-8, -22);
const ISOLATED: S = S(-13, -14);
const BACKWARD: S = S(-9, -10);
const CONNECTED: [S; 8] = [S(0, 0), S(2, 0), S(6, 4), S(9, 7), S(18, 16), S(36, 34), S(60, 60), S(0, 0)];
const PASSED: [S; 8] = [S(0, 0), S(0, 10), S(0, 16), S(8, 32), S(28, 58), S(60, 100), S(100, 160), S(0, 0)];
const PASSED_FREE: [i32; 8] = [0, 0, 4, 10, 20, 36, 60, 0];
const BISHOP_PAIR: S = S(26, 48);
const ROOK_OPEN: S = S(28, 12);
const ROOK_HALF_OPEN: S = S(13, 8);
const ROOK_SEVENTH: S = S(8, 20);
const OUTPOST: S = S(24, 16);
const PAWN_THREAT: S = S(52, 42);
const MINOR_THREAT: S = S(34, 34);
const HANGING: S = S(22, 20);
const SHIELD: i32 = 12;
const KING_OPEN_FILE: i32 = 20;
const ATTACK_WEIGHT: [i32; 6] = [0, 22, 22, 32, 52, 0];
const CHECK_WEIGHT: [i32; 6] = [0, 44, 28, 52, 44, 0];

fn file_of(sq: usize) -> u64 {
    FILE_A << (sq & 7)
}
fn beside(bb: u64) -> u64 {
    (bb & !FILE_A) >> 1 | (bb & !FILE_H) << 1
}
/// All squares on ranks in front of `sq`, seen from `color`.
fn ahead(color: usize, sq: usize) -> u64 {
    let r = sq >> 3;
    if color == WHITE {
        if r == 7 { 0 } else { !0 << (8 * (r + 1)) }
    } else {
        (1u64 << (8 * r)) - 1
    }
}
fn distance(a: usize, b: usize) -> i32 {
    let df = ((a & 7) as i32 - (b & 7) as i32).abs();
    let dr = ((a >> 3) as i32 - (b >> 3) as i32).abs();
    df.max(dr)
}

struct Side {
    pawn_att: u64,
    minor_att: u64,
    all: u64,
    twice: u64,
    king_danger: i32,
    king_hits: i32,
}

pub fn evaluate(b: &Board) -> i32 {
    let mut total = S(0, 0);
    let mut phase = 0;
    let mut sides = [side_attacks(b, WHITE), side_attacks(b, BLACK)];
    for us in [WHITE, BLACK] {
        let mut s = S(0, 0);
        s += pieces(b, us, &mut sides, &mut phase);
        s += pawns(b, us, &sides);
        if us == WHITE {
            total += s;
        } else {
            total -= s;
        }
    }
    for us in [WHITE, BLACK] {
        let mut s = threats(b, us, &sides);
        s -= king_risk(b, us, &sides);
        if us == WHITE {
            total += s;
        } else {
            total -= s;
        }
    }
    let phase = phase.min(MAX_PHASE);
    let eg = total.1 * scale(b, total.1) / 64;
    let mut score = (total.0 * phase + eg * (MAX_PHASE - phase)) / MAX_PHASE;
    score += mop_up(b, score);
    (if b.us() == WHITE { score } else { -score }) + TEMPO
}

fn side_attacks(b: &Board, us: usize) -> Side {
    let pawn_att = att::pawn_set(us, b.of(us, PAWN));
    let king = att::king(b.king_sq(us));
    Side { pawn_att, minor_att: 0, all: pawn_att | king, twice: pawn_att & king, king_danger: 0, king_hits: 0 }
}

fn pieces(b: &Board, us: usize, sides: &mut [Side; 2], phase: &mut i32) -> S {
    let them = us ^ 1;
    let flip = if us == WHITE { 0 } else { 56 };
    let occ = b.occ();
    let own_pawns = b.of(us, PAWN);
    let enemy_pawns = b.of(them, PAWN);
    let king = b.king_sq(them);
    let zone = att::king(king) | 1 << king;
    let area = !(b.colors[us] & (b.kinds[KING] | b.kinds[PAWN])) & !sides[them].pawn_att;
    let mut s = S(0, 0);
    s += SQUARES[KING][b.king_sq(us) ^ flip];
    for kind in KNIGHT..=QUEEN {
        let mut bb = b.of(us, kind);
        while bb != 0 {
            let sq = pop(&mut bb);
            *phase += PHASE[kind];
            s += SQUARES[kind][sq ^ flip];
            let reach = match kind {
                KNIGHT => att::knight(sq),
                BISHOP => att::bishop(sq, occ ^ b.of(us, QUEEN)),
                ROOK => att::rook(sq, occ ^ b.of(us, QUEEN) ^ b.of(us, ROOK)),
                _ => att::queen(sq, occ),
            };
            let (value, zero) = MOBILITY[kind];
            s += value * ((reach & area).count_ones() as i32 - zero);
            let side = &mut sides[us];
            side.twice |= side.all & reach;
            side.all |= reach;
            if kind <= BISHOP {
                side.minor_att |= reach;
            }
            if reach & zone != 0 {
                side.king_hits += 1;
                side.king_danger += ATTACK_WEIGHT[kind] + 8 * (reach & zone).count_ones() as i32;
            }
            if kind == ROOK {
                if file_of(sq) & own_pawns == 0 {
                    s += if file_of(sq) & enemy_pawns == 0 { ROOK_OPEN } else { ROOK_HALF_OPEN };
                }
                if (sq ^ flip) >> 3 == 6 {
                    s += ROOK_SEVENTH;
                }
            }
            if kind <= BISHOP {
                let rank = (sq ^ flip) >> 3;
                let chasers = beside(file_of(sq)) & ahead(us, sq) & enemy_pawns;
                if (3..=5).contains(&rank) && chasers == 0 && sides[us].pawn_att >> sq & 1 != 0 {
                    s += OUTPOST;
                }
            }
        }
    }
    if b.of(us, BISHOP).count_ones() >= 2 {
        s += BISHOP_PAIR;
    }
    s
}

fn pawns(b: &Board, us: usize, sides: &[Side; 2]) -> S {
    let them = us ^ 1;
    let flip = if us == WHITE { 0 } else { 56 };
    let own = b.of(us, PAWN);
    let enemy = b.of(them, PAWN);
    let mut s = S(0, 0);
    let mut bb = own;
    while bb != 0 {
        let sq = pop(&mut bb);
        let rank = (sq ^ flip) >> 3;
        let front = ahead(us, sq);
        let file = file_of(sq);
        let near = beside(file);
        s += SQUARES[PAWN][sq ^ flip];
        if own & file & front != 0 {
            s += DOUBLED;
        }
        let next = if us == WHITE { sq + 8 } else { sq - 8 };
        if own & near == 0 {
            s += ISOLATED;
        } else if own & near & !front == 0 && sides[them].pawn_att >> next & 1 != 0 {
            s += BACKWARD;
        }
        if att::pawn(them, sq) & own != 0 || beside(1 << sq) & own != 0 {
            s += CONNECTED[rank];
        }
        if enemy & front & (file | near) == 0 && own & file & front == 0 {
            s += PASSED[rank];
            let free = PASSED_FREE[rank];
            let path = file & front;
            let mut bonus = 0;
            if b.occ() >> next & 1 == 0 {
                bonus += free / 2;
                if path & (b.colors[them] | sides[them].all) == 0 {
                    bonus += free;
                }
            }
            let kings = distance(b.king_sq(them), next) * 5 - distance(b.king_sq(us), next) * 3;
            s += S(bonus / 3, bonus + if rank >= 3 { kings * (rank as i32 - 2) / 2 } else { 0 });
        }
    }
    s
}

fn threats(b: &Board, us: usize, sides: &[Side; 2]) -> S {
    let them = us ^ 1;
    let men = b.colors[them] & !(b.kinds[PAWN] | b.kinds[KING]);
    let mut s = S(0, 0);
    s += PAWN_THREAT * (sides[us].pawn_att & men).count_ones() as i32;
    let heavy = men & (b.kinds[ROOK] | b.kinds[QUEEN]);
    s += MINOR_THREAT * (sides[us].minor_att & heavy & !sides[us].pawn_att).count_ones() as i32;
    let loose = b.colors[them] & !b.kinds[KING] & sides[us].all & !sides[them].all;
    s += HANGING * loose.count_ones() as i32;
    s
}

/// Danger around our king, from the enemy pieces that reach it.
fn king_risk(b: &Board, us: usize, sides: &[Side; 2]) -> S {
    let them = us ^ 1;
    let king = b.king_sq(us);
    let attacker = &sides[them];
    let own_pawns = b.of(us, PAWN);
    let mut weak = 0;
    let centre = (king & 7).clamp(1, 6);
    for f in centre - 1..=centre + 1 {
        let file = FILE_A << f;
        let guard = own_pawns & file & ahead(us, king);
        if guard == 0 {
            weak += KING_OPEN_FILE;
        } else {
            let sq = if us == WHITE { guard.trailing_zeros() } else { 63 - guard.leading_zeros() } as usize;
            weak += SHIELD * (((sq >> 3) as i32 - (king >> 3) as i32).abs() - 1).clamp(0, 2) / 2;
        }
    }
    if b.of(them, QUEEN) == 0 {
        weak /= 2;
    }
    let mut danger = weak;
    if attacker.king_hits >= 2 || (attacker.king_hits == 1 && b.of(them, QUEEN) != 0) {
        danger += attacker.king_danger;
        let occ = b.occ();
        let safe = !b.colors[them] & (!sides[us].all | attacker.twice & !sides[us].twice & att::king(king));
        let rook = att::rook(king, occ);
        let bishop = att::bishop(king, occ);
        for (kind, from_king) in [(KNIGHT, att::knight(king)), (BISHOP, bishop), (ROOK, rook), (QUEEN, rook | bishop)] {
            let mut bb = b.of(them, kind);
            let mut reach = 0;
            while bb != 0 {
                let sq = pop(&mut bb);
                reach |= match kind {
                    KNIGHT => att::knight(sq),
                    BISHOP => att::bishop(sq, occ),
                    ROOK => att::rook(sq, occ),
                    _ => att::queen(sq, occ),
                };
            }
            if reach & from_king & safe != 0 {
                danger += CHECK_WEIGHT[kind];
            }
        }
        let holes = att::king(king) & attacker.all & !(sides[us].twice | sides[us].pawn_att);
        danger += 12 * holes.count_ones() as i32;
        if b.of(them, QUEEN) == 0 {
            danger = danger * 2 / 5;
        }
    }
    S(weak / 2 + danger * danger.min(600) / 420, danger / 10)
}

/// Endgame factor out of 64: small when the better side can hardly win.
fn scale(b: &Board, eg: i32) -> i32 {
    let strong = if eg >= 0 { WHITE } else { BLACK };
    let weak = strong ^ 1;
    let pawns = b.of(strong, PAWN).count_ones() as i32;
    let value = |c: usize| -> i32 {
        (KNIGHT..=QUEEN).map(|k| [0, 3, 3, 5, 9][k] * b.of(c, k).count_ones() as i32).sum()
    };
    let (ours, theirs) = (value(strong), value(weak));
    if pawns == 0 && ours - theirs <= 3 {
        return if ours < 5 { 2 } else { 10 };
    }
    let bishops = b.kinds[BISHOP];
    const DARK: u64 = 0xAA55_AA55_AA55_AA55;
    let opposite = b.of(WHITE, BISHOP).count_ones() == 1
        && b.of(BLACK, BISHOP).count_ones() == 1
        && (bishops & DARK).count_ones() == 1;
    if opposite {
        return if ours == 3 && theirs == 3 { 30 } else { 48 };
    }
    (44 + 5 * pawns).min(64)
}

/// Against a bare king: drive it to the edge and bring our king closer.
fn mop_up(b: &Board, score: i32) -> i32 {
    let strong = if score >= 0 { WHITE } else { BLACK };
    let weak = strong ^ 1;
    if b.colors[weak] != b.of(weak, KING) || score.abs() < 300 {
        return 0;
    }
    let wk = b.king_sq(weak);
    let (f, r) = ((wk & 7) as i32, (wk >> 3) as i32);
    let edge = (3 - f).max(f - 4) + (3 - r).max(r - 4);
    let bonus = 200 + 20 * edge + 8 * (7 - distance(wk, b.king_sq(strong)));
    if strong == WHITE { bonus } else { -bonus }
}

/// Material left for attacking, from 0 (endgame) to MAX_PHASE.
pub fn phase(b: &Board) -> i32 {
    (KNIGHT..=QUEEN).map(|k| PHASE[k] * b.kinds[k].count_ones() as i32).sum::<i32>().min(MAX_PHASE)
}

/// What a move gains on the square tables, for the mover. No threats, no exchange.
pub fn square_gain(b: &Board, m: Move, phase: i32) -> i32 {
    let flip = if b.us() == WHITE { 0 } else { 56 };
    let kind = piece_kind(b.piece_on(m.from()));
    let (old, new) = (SQUARES[kind][m.from() ^ flip], SQUARES[kind][m.to() ^ flip]);
    ((new.0 - old.0) * phase + (new.1 - old.1) * (MAX_PHASE - phase)) / MAX_PHASE
}
