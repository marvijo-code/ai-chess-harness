//! Position judgement, second version. Every feature is a named count with its
//! own weight; the weights live in `weights.rs` and are fitted on the engine's
//! own games (see `lab.rs`). No outside games, labels or values are used.
//!
//! The same code serves play and fitting: a `Sink` either adds the weights up
//! or writes down which features were seen.

use crate::attacks::{self as att, pop, FILE_A, FILE_H};
use crate::board::Board;
use crate::types::*;
use crate::weights::{DANGER, EG, ENDING, MG};

// Linear features: one middlegame and one endgame weight each.
pub const SQUARE: usize = 0; // kind * 64 + square from the owner's side
pub const MOBILITY: [usize; 4] = [384, 393, 407, 422]; // knight 9, bishop 14, rook 15, queen 28
pub const DOUBLED: usize = 450;
pub const ISOLATED: usize = 451; // + 1 when no enemy pawn stands in front
pub const BACKWARD: usize = 453; // + 1 likewise
pub const PHALANX: usize = 455; // by rank
pub const SUPPORTED: usize = 463;
pub const PASSED: usize = 471;
pub const PASSED_LINKED: usize = 479;
pub const PASSED_FREE: usize = 487;
pub const PASSED_SAFE: usize = 495;
pub const PASSED_OWN_KING: usize = 503; // by distance to the square in front
pub const PASSED_THEIR_KING: usize = 511;
pub const CANDIDATE: usize = 519;
pub const PASSED_ROOK: usize = 527;
pub const PAIR: usize = 528;
pub const ROOK_OPEN: usize = 529;
pub const ROOK_HALF_OPEN: usize = 530;
pub const ROOK_SEVENTH: usize = 531;
pub const OUTPOST: usize = 532; // knight, bishop
pub const SHELTERED_MINOR: usize = 534;
pub const BISHOP_OWN_COLOUR: usize = 535; // own pawns on the bishop's colour
pub const KNIGHT_PAWNS: usize = 536; // pawns on the board per knight
pub const ROOK_PAWNS: usize = 537;
pub const PAWN_HITS: usize = 538; // by victim kind, 6 each
pub const MINOR_HITS: usize = 544;
pub const ROOK_HITS: usize = 550;
pub const KING_HITS: usize = 556;
pub const HANGING: usize = 562;
pub const PUSH_HITS: usize = 563;
pub const CONTESTED: usize = 564; // enemy reach we also cover
pub const SPACE: usize = 565;
pub const TO_MOVE: usize = 566;
pub const SHELTER: usize = 567; // nearest own pawn in front of the king: 0..3 away, 4 = none
pub const STORM: usize = 572; // nearest enemy pawn in front: 0..3 away, 4 = far or none
pub const QUEEN_EYED: usize = 577; // enemy slider lined up with our queen
pub const PINNED: usize = 578;
pub const LINEAR: usize = 579;

// King danger features. Their sum is squared, so threats multiply.
pub const D_BASE: usize = 0;
pub const D_PIECE: usize = 1; // knight, bishop, rook, queen that reach the ring
pub const D_RING: usize = 5; // ring squares reached, counted per piece
pub const D_CHECK: usize = 6; // safe check by kind
pub const D_LOOSE_CHECK: usize = 10; // check that can be captured
pub const D_HOLE: usize = 11; // ring square attacked and badly defended
pub const D_NO_QUEEN: usize = 12;
pub const D_SHELTER: usize = 13; // like SHELTER
pub const D_STORM: usize = 18;
pub const D_FLANK: usize = 23; // our reach on the king's side of the board
pub const D_FLANK_GUARD: usize = 24;
pub const D_PINNED: usize = 25;
pub const D_KNIGHT_GUARD: usize = 26;
pub const DANGERS: usize = 27;

/// Weights are in eighths of a centipawn.
pub const UNIT: i32 = 8;
pub const MAX_DANGER: i32 = 800;
pub const MAX_PHASE: i32 = 24;

pub trait Sink {
    fn lin(&mut self, side: usize, feature: usize, n: i32);
    /// `side` is the attacker.
    fn danger(&mut self, side: usize, feature: usize, n: i32);
}

#[derive(Default)]
struct Sum {
    mg: i32,
    eg: i32,
    danger: [i32; 2],
}

impl Sink for Sum {
    #[inline(always)]
    fn lin(&mut self, side: usize, i: usize, n: i32) {
        let n = if side == WHITE { n } else { -n };
        self.mg += MG[i] as i32 * n;
        self.eg += EG[i] as i32 * n;
    }
    #[inline(always)]
    fn danger(&mut self, side: usize, i: usize, n: i32) {
        self.danger[side] += DANGER[i] as i32 * n;
    }
}

/// Middlegame and endgame sum for White before the endgame factor, and the phase.
#[inline(always)]
pub fn halves(b: &Board) -> (i32, i32, i32) {
    let mut s = Sum::default();
    let phase = features(b, &mut s);
    let [w, k] = s.danger.map(|d| d.clamp(0, MAX_DANGER));
    (s.mg + w * w / 64 - k * k / 64, s.eg + w - k, phase)
}

/// Centipawns for the side to move.
pub fn evaluate(b: &Board) -> i32 {
    let (mg, eg, phase) = halves(b);
    let eg = (eg as i64 * scale(b, if eg >= 0 { WHITE } else { BLACK }) as i64 / 64) as i32;
    let score = (mg * phase + eg * (MAX_PHASE - phase)) / (MAX_PHASE * UNIT);
    let score = score + mop_up(b, score);
    if b.us() == WHITE { score } else { -score }
}

fn beside(bb: u64) -> u64 {
    (bb & !FILE_A) >> 1 | (bb & !FILE_H) << 1
}
fn forward(color: usize, bb: u64) -> u64 {
    if color == WHITE { bb << 8 } else { bb >> 8 }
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
fn distance(a: usize, b: usize) -> usize {
    (a & 7).abs_diff(b & 7).max((a >> 3).abs_diff(b >> 3))
}

const DARK: u64 = 0xAA55_AA55_AA55_AA55;
const LIGHT: u64 = !DARK;
const MIDDLE_FILES: u64 = FILE_A << 2 | FILE_A << 3 | FILE_A << 4 | FILE_A << 5;
const LEFT: u64 = FILE_A | FILE_A << 1 | FILE_A << 2 | FILE_A << 3;

#[derive(Clone, Copy, Default)]
struct Reach {
    by: [u64; 6],
    all: u64,
    twice: u64,
    /// Kinds seen by a piece on the enemy king's square, per kind.
    ring_pieces: [i32; 4],
    ring_squares: i32,
}

/// Reports every feature and returns the phase, 0 to 24.
pub fn features<T: Sink>(b: &Board, t: &mut T) -> i32 {
    let occ = b.occ();
    let mut reach = [Reach::default(); 2];
    for us in [WHITE, BLACK] {
        let p = b.of(us, PAWN);
        let att = att::pawn_set(us, p);
        let king = att::king(b.king_sq(us));
        let both = {
            let (l, r) = if us == WHITE {
                ((p & !FILE_A) << 7, (p & !FILE_H) << 9)
            } else {
                ((p & !FILE_A) >> 9, (p & !FILE_H) >> 7)
            };
            l & r
        };
        reach[us].by[PAWN] = att;
        reach[us].by[KING] = king;
        reach[us].all = att | king;
        reach[us].twice = att & king | both;
    }
    let pins = [b.pinned(WHITE), b.pinned(BLACK)];
    let mut phase = 0;
    for us in [WHITE, BLACK] {
        phase += pieces(b, us, &mut reach, &pins, t);
    }
    t.lin(b.us(), TO_MOVE, 1);
    for us in [WHITE, BLACK] {
        pawns(b, us, &reach, t);
        threats(b, us, &reach, t);
        king_danger(b, us, &reach, &pins, occ, t);
        t.lin(us, PINNED, pins[us].count_ones() as i32);
    }
    phase.min(MAX_PHASE)
}

fn pieces<T: Sink>(b: &Board, us: usize, reach: &mut [Reach; 2], pins: &[u64; 2], t: &mut T) -> i32 {
    let them = us ^ 1;
    let flip = if us == WHITE { 0 } else { 56 };
    let occ = b.occ();
    let own_pawns = b.of(us, PAWN);
    let enemy_pawns = b.of(them, PAWN);
    let king = b.king_sq(them);
    let ring = att::king(king) | 1 << king;
    // Blocked pawns and pawns still at home are poor squares to count on.
    let home = if us == WHITE { 0xFF00u64 } else { 0xFF00u64 << 40 };
    let stuck = own_pawns & (home | forward(them, occ));
    let area = !(stuck | b.of(us, KING) | reach[them].by[PAWN]);
    let mut phase = 0;
    let own_king = b.king_sq(us);
    t.lin(us, SQUARE + KING * 64 + (own_king ^ flip), 1);
    for kind in KNIGHT..=QUEEN {
        let mut bb = b.of(us, kind);
        while bb != 0 {
            let sq = pop(&mut bb);
            phase += [0, 1, 1, 2, 4][kind];
            t.lin(us, SQUARE + kind * 64 + (sq ^ flip), 1);
            let mut r = match kind {
                KNIGHT => att::knight(sq),
                BISHOP => att::bishop(sq, occ ^ b.of(us, QUEEN)),
                ROOK => att::rook(sq, occ ^ b.of(us, QUEEN) ^ b.of(us, ROOK)),
                _ => att::queen(sq, occ),
            };
            if pins[us] >> sq & 1 != 0 {
                r &= att::line(own_king, sq);
            }
            t.lin(us, MOBILITY[kind - 1] + (r & area).count_ones() as usize, 1);
            let side = &mut reach[us];
            side.twice |= side.all & r;
            side.all |= r;
            side.by[kind] |= r;
            if r & ring != 0 {
                side.ring_pieces[kind - 1] += 1;
                side.ring_squares += (r & ring).count_ones() as i32;
            }
            let file = FILE_A << (sq & 7);
            let rank = (sq ^ flip) >> 3;
            match kind {
                KNIGHT | BISHOP => {
                    let chasers = beside(file) & ahead(us, sq) & enemy_pawns;
                    if (3..=5).contains(&rank) && chasers == 0 && reach[us].by[PAWN] >> sq & 1 != 0 {
                        t.lin(us, OUTPOST + kind - KNIGHT, 1);
                    }
                    if forward(us, 1 << sq) & b.kinds[PAWN] != 0 {
                        t.lin(us, SHELTERED_MINOR, 1);
                    }
                    if kind == KNIGHT {
                        t.lin(us, KNIGHT_PAWNS, b.kinds[PAWN].count_ones() as i32 - 8);
                    } else {
                        let colour = if DARK >> sq & 1 != 0 { DARK } else { LIGHT };
                        t.lin(us, BISHOP_OWN_COLOUR, (own_pawns & colour).count_ones() as i32);
                    }
                }
                ROOK => {
                    t.lin(us, ROOK_PAWNS, b.kinds[PAWN].count_ones() as i32 - 8);
                    if file & own_pawns == 0 {
                        t.lin(us, if file & enemy_pawns == 0 { ROOK_OPEN } else { ROOK_HALF_OPEN }, 1);
                    }
                    let last = if us == WHITE { 7 } else { 0 };
                    let seventh = 0xFFu64 << (sq & 56);
                    if rank == 6 && (king >> 3 == last || enemy_pawns & seventh != 0) {
                        t.lin(us, ROOK_SEVENTH, 1);
                    }
                }
                _ => {
                    let lined = (att::rook(sq, 0) & b.of(them, ROOK)) | (att::bishop(sq, 0) & b.of(them, BISHOP));
                    let mut l = lined;
                    while l != 0 {
                        let between = att::between(sq, pop(&mut l)) & occ;
                        if between & between.wrapping_sub(1) == 0 {
                            t.lin(us, QUEEN_EYED, 1);
                            break;
                        }
                    }
                }
            }
        }
    }
    let bishops = b.of(us, BISHOP);
    if bishops & DARK != 0 && bishops & LIGHT != 0 {
        t.lin(us, PAIR, 1);
    }
    phase
}

fn pawns<T: Sink>(b: &Board, us: usize, reach: &[Reach; 2], t: &mut T) {
    let them = us ^ 1;
    let flip = if us == WHITE { 0 } else { 56 };
    let (own, enemy, occ) = (b.of(us, PAWN), b.of(them, PAWN), b.occ());
    let mut bb = own;
    while bb != 0 {
        let sq = pop(&mut bb);
        let rank = (sq ^ flip) >> 3;
        let front = ahead(us, sq);
        let file = FILE_A << (sq & 7);
        let near = beside(file);
        let next = if us == WHITE { sq + 8 } else { sq - 8 };
        t.lin(us, SQUARE + (sq ^ flip), 1);
        let behind_own = own & file & front != 0;
        let open = (enemy & file & front == 0) as usize;
        let phalanx = beside(1 << sq) & own != 0;
        let supported = att::pawn(them, sq) & own != 0;
        if behind_own {
            t.lin(us, DOUBLED, 1);
        }
        if own & near == 0 {
            t.lin(us, ISOLATED + open, 1);
        } else if own & near & !front == 0 && reach[them].by[PAWN] >> next & 1 != 0 {
            t.lin(us, BACKWARD + open, 1);
        }
        if phalanx {
            t.lin(us, PHALANX + rank, 1);
        }
        if supported {
            t.lin(us, SUPPORTED + rank, 1);
        }
        if behind_own || open == 0 {
            continue;
        }
        let stoppers = enemy & front & near;
        if stoppers == 0 {
            t.lin(us, PASSED + rank, 1);
            if phalanx || supported {
                t.lin(us, PASSED_LINKED + rank, 1);
            }
            if occ >> next & 1 == 0 {
                t.lin(us, PASSED_FREE + rank, 1);
            }
            if file & front & (b.colors[them] | reach[them].all) == 0 {
                t.lin(us, PASSED_SAFE + rank, 1);
            }
            if rank >= 3 {
                let weight = rank as i32 - 2;
                t.lin(us, PASSED_OWN_KING + distance(b.king_sq(us), next), weight);
                t.lin(us, PASSED_THEIR_KING + distance(b.king_sq(them), next), weight);
            }
            if b.of(us, ROOK) & file & !front != 0 {
                t.lin(us, PASSED_ROOK, 1);
            }
        } else if (own & near & !front).count_ones() >= stoppers.count_ones() {
            t.lin(us, CANDIDATE + rank, 1);
        }
    }
}

fn threats<T: Sink>(b: &Board, us: usize, reach: &[Reach; 2], t: &mut T) {
    let them = us ^ 1;
    let (ours, theirs) = (&reach[us], &reach[them]);
    let men = b.colors[them] & !b.kinds[KING];
    let firm = theirs.by[PAWN] | theirs.twice & !ours.twice;
    let weak = men & !firm;
    for kind in PAWN..=QUEEN {
        let victims = b.of(them, kind);
        let aim = |t: &mut T, feature: usize, from: u64, on: u64| {
            let n = (from & on).count_ones() as i32;
            if n > 0 {
                t.lin(us, feature + kind, n);
            }
        };
        if kind != PAWN {
            aim(t, PAWN_HITS, ours.by[PAWN], victims);
        }
        let minor = ours.by[KNIGHT] | ours.by[BISHOP];
        aim(t, MINOR_HITS, minor, if kind >= ROOK { victims } else { victims & weak });
        aim(t, ROOK_HITS, ours.by[ROOK], if kind == QUEEN { victims } else { victims & weak });
        aim(t, KING_HITS, ours.by[KING], victims & weak);
    }
    t.lin(us, HANGING, (men & ours.all & !theirs.all).count_ones() as i32);
    let occ = b.occ();
    let third = if us == WHITE { 0xFF_0000u64 } else { 0xFF_0000u64 << 24 };
    let step = forward(us, b.of(us, PAWN)) & !occ;
    let push = (step | forward(us, step & third) & !occ) & !theirs.by[PAWN] & (ours.all | !theirs.all);
    t.lin(us, PUSH_HITS, (att::pawn_set(us, push) & men & !b.kinds[PAWN]).count_ones() as i32);
    t.lin(us, CONTESTED, (theirs.all & !firm & ours.all & !b.colors[them]).count_ones() as i32);
    let camp = if us == WHITE { 0xFFFF_FF00u64 } else { 0xFFFF_FFu64 << 32 };
    let room = camp & MIDDLE_FILES & !b.of(us, PAWN) & !theirs.by[PAWN];
    t.lin(us, SPACE, (room & (ours.all | !theirs.all)).count_ones() as i32);
}

/// `us` attacks the king of the other side.
fn king_danger<T: Sink>(b: &Board, us: usize, reach: &[Reach; 2], pins: &[u64; 2], occ: u64, t: &mut T) {
    let them = us ^ 1;
    let king = b.king_sq(them);
    let (ours, theirs) = (&reach[us], &reach[them]);
    t.danger(us, D_BASE, 1);
    let centre = (king & 7).clamp(1, 6);
    let front = ahead(them, king) | 0xFFu64 << (king & 56);
    for f in centre - 1..=centre + 1 {
        let file = (FILE_A << f) & front;
        let gap = |pawns: u64| -> usize {
            if pawns == 0 {
                return 4;
            }
            let sq = if them == WHITE { pawns.trailing_zeros() } else { 63 - pawns.leading_zeros() } as usize;
            (sq >> 3).abs_diff(king >> 3).min(4)
        };
        let (cover, storm) = (gap(b.of(them, PAWN) & file), gap(b.of(us, PAWN) & file));
        t.lin(them, SHELTER + cover, 1);
        t.lin(us, STORM + storm, 1);
        t.danger(us, D_SHELTER + cover, 1);
        t.danger(us, D_STORM + storm, 1);
    }
    if b.of(us, QUEEN) == 0 {
        t.danger(us, D_NO_QUEEN, 1);
    }
    for k in 0..4 {
        if ours.ring_pieces[k] > 0 {
            t.danger(us, D_PIECE + k, ours.ring_pieces[k]);
        }
    }
    t.danger(us, D_RING, ours.ring_squares);
    let ring = att::king(king);
    let open = !b.colors[us];
    let safe = open & (!theirs.all | ours.twice & !theirs.twice & ring & theirs.by[KING] & !theirs.by[PAWN]);
    let (rook, bishop) = (att::rook(king, occ), att::bishop(king, occ));
    let mut loose = 0;
    for (k, from) in [att::knight(king), bishop, rook, rook | bishop].into_iter().enumerate() {
        let checks = ours.by[KNIGHT + k] & from & open;
        if checks & safe != 0 {
            t.danger(us, D_CHECK + k, 1);
        } else if k < 3 {
            loose |= checks;
        }
    }
    t.danger(us, D_LOOSE_CHECK, loose.count_ones() as i32);
    let holes = ring & ours.all & !(theirs.twice | theirs.by[PAWN]);
    t.danger(us, D_HOLE, holes.count_ones() as i32);
    let half = if king & 7 < 3 {
        LEFT
    } else if king & 7 > 4 {
        !LEFT
    } else {
        MIDDLE_FILES
    };
    let camp = half & if them == WHITE { 0xFF_FFFF_FFFF } else { !0u64 << 24 };
    t.danger(us, D_FLANK, ((ours.all & camp).count_ones() + (ours.twice & camp).count_ones()) as i32);
    t.danger(us, D_FLANK_GUARD, (theirs.all & camp).count_ones() as i32);
    t.danger(us, D_PINNED, pins[them].count_ones() as i32);
    t.danger(us, D_KNIGHT_GUARD, (theirs.by[KNIGHT] & (ring | 1 << king) != 0) as i32);
}

/// What kind of ending this is for the side that is better: men, its pawns, and its lead in pawns.
pub const ENDINGS: usize = 10 * 6 * 4;
pub fn ending(b: &Board, strong: usize) -> usize {
    let weak = strong ^ 1;
    let n = |c: usize, k: usize| b.of(c, k).count_ones() as i32;
    let minors = |c: usize| n(c, KNIGHT) + n(c, BISHOP);
    let worth = |c: usize| 3 * minors(c) + 5 * n(c, ROOK) + 9 * n(c, QUEEN);
    let (ours, theirs) = (worth(strong), worth(weak));
    let opposite = n(strong, BISHOP) == 1 && n(weak, BISHOP) == 1 && (b.kinds[BISHOP] & DARK).count_ones() == 1;
    let rooks = n(strong, ROOK) + n(weak, ROOK);
    let queens = n(strong, QUEEN) + n(weak, QUEEN);
    let kind = if ours == 0 && theirs == 0 {
        0
    } else if ours > theirs {
        if theirs == 0 { 1 } else { 2 }
    } else if ours < theirs {
        3
    } else if queens > 0 {
        4
    } else if opposite {
        if rooks == 0 { 5 } else { 6 }
    } else if rooks == 0 {
        7
    } else if minors(strong) == 0 {
        8
    } else {
        9
    };
    let pawns = n(strong, PAWN);
    let lead = (pawns - n(weak, PAWN)).clamp(0, 3);
    ((kind * 6 + pawns.min(5)) * 4 + lead) as usize
}

/// Endgame factor out of 64: small when `strong` can hardly win.
pub fn scale(b: &Board, strong: usize) -> i32 {
    let value = |c: usize| -> i32 { (KNIGHT..=QUEEN).map(|k| [0, 3, 3, 5, 9][k] * b.of(c, k).count_ones() as i32).sum() };
    let (ours, theirs) = (value(strong), value(strong ^ 1));
    if b.of(strong, PAWN) == 0 && ours - theirs <= 3 {
        return if ours < 5 { 2 } else { 10 };
    }
    ENDING[ending(b, strong)] as i32
}

/// Against a bare king: drive it to the edge and bring our king closer.
pub fn mop_up(b: &Board, score: i32) -> i32 {
    let strong = if score >= 0 { WHITE } else { BLACK };
    let weak = strong ^ 1;
    if b.colors[weak] != b.of(weak, KING) || score.abs() < 300 {
        return 0;
    }
    let wk = b.king_sq(weak);
    let (f, r) = ((wk & 7) as i32, (wk >> 3) as i32);
    let edge = (3 - f).max(f - 4) + (3 - r).max(r - 4);
    let bonus = 200 + 20 * edge + 8 * (7 - distance(wk, b.king_sq(strong)) as i32);
    if strong == WHITE { bonus } else { -bonus }
}

// ------------------------------------------------------------ explanations

const TOPICS: [&str; 7] = [
    "piece placement",
    "piece activity",
    "pawn structure",
    "passed pawns",
    "threats",
    "king safety",
    "attack on the king",
];

fn topic(feature: usize) -> usize {
    match feature {
        _ if feature < MOBILITY[0] => 0,
        _ if feature < DOUBLED => 1,
        _ if feature < PASSED => 2,
        PASSED..=PASSED_ROOK => 3,
        PAIR..=ROOK_PAWNS => 0,
        PAWN_HITS..=PUSH_HITS => 4,
        CONTESTED | SPACE => 1,
        QUEEN_EYED | PINNED => 4,
        SHELTER..=577 => 5,
        _ => 1,
    }
}

/// Weighted features of White minus Black, kept apart by topic.
#[derive(Default)]
struct Split {
    mg: [i32; 7],
    eg: [i32; 7],
    danger: [i32; 2],
}

impl Sink for Split {
    fn lin(&mut self, side: usize, i: usize, n: i32) {
        if i == TO_MOVE {
            return;
        }
        let n = if side == WHITE { n } else { -n };
        self.mg[topic(i)] += MG[i] as i32 * n;
        self.eg[topic(i)] += EG[i] as i32 * n;
    }
    fn danger(&mut self, side: usize, i: usize, n: i32) {
        self.danger[side] += DANGER[i] as i32 * n;
    }
}

const MEN: [(i32, &str); 5] = [(1, "pawn"), (3, "knight"), (3, "bishop"), (5, "rook"), (9, "queen")];

/// Centipawns by topic, seen from `us`. The last topic is our attack, the one before it our own safety.
fn split(b: &Board, us: usize) -> [i32; 7] {
    let mut s = Split::default();
    let phase = features(b, &mut s);
    let mix = |mg: i32, eg: i32| (mg * phase + eg * (MAX_PHASE - phase)) / (MAX_PHASE * UNIT);
    let sign = if us == WHITE { 1 } else { -1 };
    let mut out = [0; 7];
    for t in 0..7 {
        out[t] = sign * mix(s.mg[t], s.eg[t]);
    }
    let heat = |side: usize| {
        let d = s.danger[side].clamp(0, MAX_DANGER);
        mix(d * d / 64, d)
    };
    out[5] -= heat(us ^ 1);
    out[6] += heat(us);
    let men: i32 = MEN
        .iter()
        .enumerate()
        .map(|(k, m)| 100 * m.0 * (b.of(us, k).count_ones() as i32 - b.of(us ^ 1, k).count_ones() as i32))
        .sum();
    out[0] -= men;
    out
}

/// Why this line: what it wins or gives, and which topics change most. Straight from the evaluation.
pub fn explain(root: &Board, line: &[Move], mate: Option<i32>) -> String {
    let Some(first) = line.first() else { return String::new() };
    if let Some(n) = mate {
        return if n > 0 { format!("Forces mate in {n}.") } else { format!("Cannot stop mate in {}, holds out longest.", -n) };
    }
    let us = root.us();
    let mut end = *root;
    let mut last_quiet = *root;
    for &m in line.iter().take(16) {
        end = end.make(m);
        if !end.in_check() && !m.is_noisy() {
            last_quiet = end;
        }
    }
    let end = if last_quiet.key == root.key { end } else { last_quiet };
    let mut parts = Vec::new();
    let (mut won, mut lost) = (Vec::new(), Vec::new());
    for (k, m) in MEN.iter().enumerate() {
        let gone = |c: usize| root.of(c, k).count_ones() as i32 - end.of(c, k).count_ones() as i32;
        let net = gone(us ^ 1) - gone(us);
        let name = if net.abs() == 1 { format!("a {}", m.1) } else { format!("{} {}s", net.abs(), m.1) };
        match net {
            1.. => won.push(name),
            0 => {}
            _ => lost.push(name),
        }
    }
    match (won.is_empty(), lost.is_empty()) {
        (false, true) => parts.push(format!("wins {}", won.join(" and "))),
        (true, false) => parts.push(format!("gives up {}", lost.join(" and "))),
        (false, false) => parts.push(format!("gets {} for {}", won.join(" and "), lost.join(" and "))),
        _ => {}
    }
    let (a, z) = (split(root, us), split(&end, us));
    let mut change: Vec<(i32, usize)> = (0..7).map(|t| (z[t] - a[t], t)).collect();
    change.sort_by_key(|c| -c.0.abs());
    let word = |up: bool| {
        let list: Vec<String> = change
            .iter()
            .filter(|c| if up { c.0 >= 12 } else { c.0 <= -12 })
            .take(2)
            .map(|c| format!("{} ({:+.2})", TOPICS[c.1], c.0 as f32 / 100.0))
            .collect();
        list.join(" and ")
    };
    let (better, worse) = (word(true), word(false));
    if !better.is_empty() {
        parts.push(format!("improves {better}"));
    }
    if !worse.is_empty() {
        parts.push(format!("at the cost of {worse}"));
    }
    if parts.is_empty() {
        parts.push("keeps the balance, no better plan found".to_string());
    }
    let from = ["pawn", "knight", "bishop", "rook", "queen", "king"][piece_kind(root.piece_on(first.from()))];
    let what = if first.is_castle() {
        "Castling".to_string()
    } else {
        let verb = if first.is_capture() { "takes on" } else { "to" };
        format!("{}{} {verb} {}", from[..1].to_uppercase(), &from[1..], sq_name(first.to()))
    };
    format!("{what}: {}.", parts.join(", "))
}
