//! Hands out moves, most promising first.

use crate::board::Board;
use crate::history::{Context, History};
use crate::movegen::generate;
use crate::see::{see_ge, VALUE};
use crate::types::*;

const HASH_MOVE: i32 = 1 << 30;
const GOOD_NOISY: i32 = 1 << 26;
const REFUTATION: i32 = 1 << 24;
const BAD_NOISY: i32 = -(1 << 26);

pub struct Picker {
    list: MoveList,
    scores: [i32; 256],
    next: usize,
}

impl Picker {
    /// Every legal move.
    pub fn all(b: &Board, h: &mut History, c: &Context, hash: Move, refutations: [Move; 3]) -> Picker {
        let mut p = Picker { list: MoveList::new(), scores: [0; 256], next: 0 };
        generate(b, &mut p.list, false);
        for (i, &m) in p.list.as_slice().iter().enumerate() {
            p.scores[i] = if m == hash {
                HASH_MOVE
            } else if m.is_noisy() {
                noisy_score(b, h, m)
            } else if let Some(k) = refutations.iter().position(|&r| r == m) {
                REFUTATION - k as i32
            } else {
                quiet_score(b, h, c, m)
            };
        }
        p
    }

    /// Captures and queen promotions only.
    pub fn noisy(b: &Board, h: &mut History, hash: Move) -> Picker {
        let mut p = Picker { list: MoveList::new(), scores: [0; 256], next: 0 };
        generate(b, &mut p.list, true);
        for (i, &m) in p.list.as_slice().iter().enumerate() {
            p.scores[i] = if m == hash { HASH_MOVE } else { noisy_score(b, h, m) };
        }
        p
    }

    pub fn is_empty(&self) -> bool {
        self.list.as_slice().is_empty()
    }

    pub fn next(&mut self) -> Option<Move> {
        let n = self.list.as_slice().len();
        if self.next >= n {
            return None;
        }
        let mut best = self.next;
        for i in self.next + 1..n {
            if self.scores[i] > self.scores[best] {
                best = i;
            }
        }
        self.scores.swap(self.next, best);
        self.list.swap(self.next, best);
        self.next += 1;
        Some(self.list.as_slice()[self.next - 1])
    }

    /// The move last handed out was a capture that loses material.
    pub fn in_bad_noisy(&self) -> bool {
        self.next > 0 && self.scores[self.next - 1] < BAD_NOISY / 2
    }
}

fn noisy_score(b: &Board, h: &History, m: Move) -> i32 {
    let history = h.capture_score(b, m);
    let mut value = 16 * VALUE[b.captured_kind(m)] + history;
    if m.is_promotion() {
        if m.promo_kind() != QUEEN {
            return BAD_NOISY + value;
        }
        value += 16 * VALUE[QUEEN];
    }
    if see_ge(b, m, -history / 128) { GOOD_NOISY + value } else { BAD_NOISY + value }
}

fn quiet_score(b: &Board, h: &mut History, c: &Context, m: Move) -> i32 {
    let mut score = h.quiet_score(b, c, m) + h.pawn_score(b, m);
    // Move an attacked piece away; do not walk into an attack.
    let value = VALUE[piece_kind(b.piece_on(m.from()))];
    if value > 100 {
        if c.threats >> m.from() & 1 != 0 {
            score += value * 8;
        }
        if c.threats >> m.to() & 1 != 0 {
            score -= value * 8;
        }
    }
    score
}
