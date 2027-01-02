//! A card keeps the reason why a move fails: what the punishing line needs on
//! the board, who guards the squares where it lands, and what it costs.

use crate::attacks as att;
use crate::board::Board;
use crate::see::VALUE;
use crate::types::*;

pub const LINE: usize = 8;
/// The reason is taken from this many plies of the punishing line at most.
const REASON_PLIES: usize = 4;
const MAX_TARGETS: usize = 10;

/// The pieces after a move, without the cost of playing it.
#[derive(Clone, Copy)]
pub struct After {
    pub kinds: [u64; 6],
    pub colors: [u64; 2],
}

impl After {
    pub fn still(b: &Board) -> After {
        After { kinds: b.kinds, colors: b.colors }
    }

    pub fn of(b: &Board, m: Move) -> After {
        let mut a = After::still(b);
        let us = b.us();
        let (from, to) = (1u64 << m.from(), 1u64 << m.to());
        let kind = piece_kind(b.piece_on(m.from()));
        if m.is_capture() {
            let gone = if m.flag() == EN_PASSANT { 1u64 << (m.to() ^ 8) } else { to };
            a.kinds[b.captured_kind(m)] ^= gone;
            a.colors[us ^ 1] ^= gone;
        }
        a.kinds[kind] ^= from;
        a.kinds[if m.is_promotion() { m.promo_kind() } else { kind }] ^= to;
        a.colors[us] ^= from | to;
        if m.is_castle() {
            let rook = if m.flag() == CASTLE_K { 5u64 << (m.to() - 1) } else { 9u64 << (m.to() - 2) };
            a.kinds[ROOK] ^= rook;
            a.colors[us] ^= rook;
        }
        a
    }

    #[inline(always)]
    pub fn occ(&self) -> u64 {
        self.colors[0] | self.colors[1]
    }

    /// Pieces of both sides that attack a square.
    #[inline]
    pub fn attackers(&self, sq: usize) -> u64 {
        let occ = self.occ();
        att::pawn(BLACK, sq) & self.kinds[PAWN] & self.colors[WHITE]
            | att::pawn(WHITE, sq) & self.kinds[PAWN] & self.colors[BLACK]
            | att::knight(sq) & self.kinds[KNIGHT]
            | att::king(sq) & self.kinds[KING]
            | att::rook(sq, occ) & (self.kinds[ROOK] | self.kinds[QUEEN])
            | att::bishop(sq, occ) & (self.kinds[BISHOP] | self.kinds[QUEEN])
    }

    pub fn gives_check(&self, by: usize) -> bool {
        let king = (self.kinds[KING] & self.colors[by ^ 1]).trailing_zeros() as usize & 63;
        self.attackers(king) & self.colors[by] != 0
    }

    pub fn material(&self, side: usize) -> i32 {
        (PAWN..KING)
            .map(|k| {
                let own = (self.kinds[k] & self.colors[side]).count_ones() as i32;
                VALUE[k] * (own - (self.kinds[k] & self.colors[side ^ 1]).count_ones() as i32)
            })
            .sum()
    }
}

#[derive(Clone, Copy, Default)]
struct Target {
    sq: u8,
    guards: u8,
    attackers: u8,
}

#[derive(Clone, Copy)]
pub struct Card {
    /// The move that was asked about. `Move::NONE` means: do nothing.
    pub ask: Move,
    pub piece: u8,
    pub side: u8,
    pub depth: u8,
    pub len: u8,
    targets_len: u8,
    /// Value for the side that was asked, at most.
    pub score: i32,
    /// Material of that side right after the move.
    pub material: i32,
    /// Squares and empty lines the punishment needs, and what stands there.
    pub mask: u64,
    kinds: [u64; 6],
    colors: [u64; 2],
    targets: [Target; MAX_TARGETS],
    pub line: [Move; LINE],
}

/// Squares a move touches, castling rook and en passant victim included.
pub fn touched(m: Move) -> u64 {
    let mut t = 1u64 << m.from() | 1 << m.to();
    if m.is_castle() {
        t |= if m.flag() == CASTLE_K { 5u64 << (m.to() - 1) } else { 9u64 << (m.to() - 2) };
    } else if m.flag() == EN_PASSANT {
        t |= 1 << (m.to() ^ 8);
    }
    t
}

impl Card {
    pub const EMPTY: Card = Card {
        ask: Move::NONE,
        piece: NO_PIECE as u8,
        side: 0,
        depth: 0,
        len: 0,
        targets_len: 0,
        score: 0,
        material: 0,
        mask: 0,
        kinds: [0; 6],
        colors: [0; 2],
        targets: [Target { sq: 0, guards: 0, attackers: 0 }; MAX_TARGETS],
        line: [Move::NONE; LINE],
    };

    /// `after` is the position after the asked move, the punisher to move.
    pub fn build(after: &Board, ask: Move, piece: usize, score: i32, line: &[Move], depth: i32) -> Option<Card> {
        if line.is_empty() {
            return None;
        }
        let punisher = after.us();
        let side = punisher ^ 1;
        let pos = After::still(after);
        let base = pos.material(side);
        let mut c = Card { ask, piece: piece as u8, side: side as u8, depth: depth.clamp(0, 255) as u8, score, ..Card::EMPTY };
        c.material = base;
        c.len = line.len().min(LINE) as u8;
        c.line[..c.len as usize].copy_from_slice(&line[..c.len as usize]);
        let mut lands = 0u64;
        let mut now = base;
        for (i, &m) in line.iter().take(REASON_PLIES).enumerate() {
            let mover_kind = piece_kind(after.piece_on(m.from()));
            if i % 2 == 0 {
                c.mask |= touched(m);
                if mover_kind != KNIGHT {
                    c.mask |= att::between(m.from(), m.to());
                }
                lands |= 1 << m.to();
            }
            if m.is_capture() {
                // The capture square is right; the victim may have moved there, so count roughly.
                let victim = piece_kind(after.piece_on(m.to()).min(NO_PIECE - 1));
                now += if i % 2 == 0 { -VALUE[victim] } else { VALUE[victim] };
            }
            if i % 2 == 1 && now <= base - 100 {
                break;
            }
        }
        if is_mate(score) {
            let king = after.king_sq(side);
            c.mask |= 1 << king;
            lands |= att::king(king);
        }
        while lands != 0 && (c.targets_len as usize) < MAX_TARGETS {
            let sq = att::pop(&mut lands);
            let all = pos.attackers(sq);
            c.targets[c.targets_len as usize] = Target {
                sq: sq as u8,
                guards: (all & pos.colors[side]).count_ones() as u8,
                attackers: (all & pos.colors[punisher]).count_ones() as u8,
            };
            c.targets_len += 1;
        }
        for k in 0..6 {
            c.kinds[k] = pos.kinds[k] & c.mask;
        }
        c.colors = [pos.colors[0] & c.mask, pos.colors[1] & c.mask];
        Some(c)
    }

    /// Nothing the punishment needs was disturbed: same pieces and empty lines,
    /// no new guard on a landing square, no attacker of it gone.
    #[inline]
    pub fn holds(&self, a: &After) -> bool {
        let m = self.mask;
        if a.colors[0] & m != self.colors[0] || a.colors[1] & m != self.colors[1] {
            return false;
        }
        for k in 0..6 {
            if a.kinds[k] & m != self.kinds[k] {
                return false;
            }
        }
        let side = self.side as usize;
        self.targets[..self.targets_len as usize].iter().all(|t| {
            let all = a.attackers(t.sq as usize);
            (all & a.colors[side]).count_ones() <= t.guards as u32
                && (all & a.colors[side ^ 1]).count_ones() >= t.attackers as u32
        })
    }

    /// Our own answers inside the line. Playing one of them early is a different story.
    pub fn answers(&self, m: Move) -> bool {
        self.line[..self.len as usize].iter().skip(1).step_by(2).take(REASON_PLIES / 2).any(|&l| l == m)
    }
}

/// What the move newly attacks with profit, from the board picture alone.
pub fn new_threat(b: &Board, a: &After, m: Move) -> i32 {
    let us = b.us();
    let enemy = a.colors[us ^ 1] & !a.kinds[KING];
    let occ = a.occ();
    let to = m.to();
    let kind = if m.is_promotion() { m.promo_kind() } else { piece_kind(b.piece_on(m.from())) };
    let reach = match kind {
        PAWN => att::pawn(us, to),
        KNIGHT => att::knight(to),
        BISHOP => att::bishop(to, occ),
        ROOK => att::rook(to, occ),
        QUEEN => att::queen(to, occ),
        _ => att::king(to),
    };
    let own = if kind == KING { 20_000 } else { VALUE[kind] };
    let mut best = 0;
    let mut hits = reach & enemy;
    while hits != 0 {
        let sq = att::pop(&mut hits);
        let value = VALUE[piece_kind(b.piece_on(sq))];
        if value - own > best {
            best = value - own;
        } else if value > best && a.attackers(sq) & a.colors[us ^ 1] == 0 {
            best = value;
        }
    }
    // A line opened behind the piece that left.
    let from = m.from();
    let mut sliders = a.colors[us]
        & (att::rook(from, occ) & (a.kinds[ROOK] | a.kinds[QUEEN]) | att::bishop(from, occ) & (a.kinds[BISHOP] | a.kinds[QUEEN]))
        & !(1 << to);
    while sliders != 0 {
        let s = att::pop(&mut sliders);
        let mut hits = att::line(s, from) & att::queen(from, occ) & enemy;
        while hits != 0 {
            let sq = att::pop(&mut hits);
            if att::between(s, sq) >> from & 1 != 0 {
                let value = VALUE[piece_kind(b.piece_on(sq))];
                let own = VALUE[piece_kind(b.piece_on(s))];
                let gain = if a.attackers(sq) & a.colors[us ^ 1] == 0 { value } else { value - own };
                best = best.max(gain);
            }
        }
    }
    if kind == PAWN {
        let rank = if us == WHITE { to >> 3 } else { 7 - (to >> 3) };
        best = best.max([0, 0, 0, 0, 0, 100, 400, 0][rank]);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::{legal_moves, parse_move};
    use crate::rng::Rng;

    fn board(fen: &str) -> Board {
        att::init();
        Board::from_fen(fen).unwrap()
    }

    #[test]
    fn after_equals_make() {
        att::init();
        let mut rng = Rng(7);
        for start in [crate::board::START_FEN, "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"] {
            for _ in 0..40 {
                let mut b = Board::from_fen(start).unwrap();
                for _ in 0..60 {
                    let list = legal_moves(&b);
                    for &m in list.as_slice() {
                        let (a, c) = (After::of(&b, m), b.make(m));
                        assert!(a.kinds == c.kinds && a.colors == c.colors, "{} {}", b.fen(), m.uci());
                        assert_eq!(a.gives_check(b.us()), c.in_check(), "{} {}", b.fen(), m.uci());
                    }
                    if list.as_slice().is_empty() {
                        break;
                    }
                    b = b.make(list.as_slice()[rng.below(list.as_slice().len())]);
                }
            }
        }
    }

    /// White leaves f2: Qxf2 is mate. The card must hold for idle moves and break for real repairs.
    #[test]
    fn mate_card_matches_idle_moves_only() {
        let b = board("rnb1k1nr/pppp1ppp/8/2b1p3/2B1P2q/2N5/PPPP1PPP/R1BQK1NR w KQkq - 0 1");
        let idle = b.make_null();
        let mate = parse_move(&idle, "h4f2").unwrap();
        assert!(idle.make(mate).in_check() && legal_moves(&idle.make(mate)).as_slice().is_empty());
        let card = Card::build(&idle, Move::NONE, NO_PIECE, -(MATE - 2), &[mate], 4).unwrap();
        let holds = |m: &str| card.holds(&After::of(&b, parse_move(&b, m).unwrap()));
        assert!(holds("a2a3") && holds("h2h3") && holds("c3d5"));
        assert!(!holds("g2g3"), "blocks the line");
        assert!(!holds("d1e2") && !holds("g1h3"), "guards f2 or the king's square");
        assert!(!holds("d1f3"));
    }

    #[test]
    fn threat_sees_forks_and_open_lines() {
        let b = board("4k3/8/8/3q4/8/2N5/8/3RK3 w - - 0 1");
        let m = parse_move(&b, "c3b1").unwrap();
        assert_eq!(new_threat(&b, &After::of(&b, m), m), 0);
        let m = parse_move(&b, "c3e2").unwrap();
        assert_eq!(new_threat(&b, &After::of(&b, m), m), 0);
        let b = board("4k3/8/8/3q4/8/3N4/8/3RK3 w - - 0 1");
        let m = parse_move(&b, "d3b2").unwrap();
        assert!(new_threat(&b, &After::of(&b, m), m) >= 400, "the rook looks at the queen");
    }
}
