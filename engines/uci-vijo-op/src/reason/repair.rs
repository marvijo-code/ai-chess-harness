//! Candidate moves from cards. Every legal move gets a cheap guess of its value
//! from the cards that speak about it, without looking at a new position:
//! moves that leave the threat alone are answered by the threat card, moves that
//! disturb it may be the cure, and moves that carry out our own chance come first.

use super::card::{new_threat, touched, After, Card};
use super::Mind;
use crate::board::Board;
use crate::classic::square_gain;
use crate::movegen::legal_moves;
use crate::see::{see_ge, VALUE};
use crate::types::*;

/// Why a move is on the list. The explanation uses it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Why {
    /// Nothing special: improves the position a little.
    Plan,
    /// Wins material or gives check.
    Chance,
    /// Disturbs what hits us.
    Repair,
    /// Answered by a card: it does not stop the threat.
    Idle,
    /// Answered by a card: the piece is lost where it lands.
    Loses,
    /// Answered by a card from an earlier position.
    Known,
}

#[derive(Clone, Copy)]
pub struct Cand {
    pub mv: Move,
    /// Value for the side that plays it: a guess from cards, or the answer once asked.
    pub value: i32,
    pub child: u32,
    pub why: Why,
    /// Share of the attention this move deserves before it is asked.
    pub weight: f32,
}

/// Exchange value of a move in coarse steps, for the mover.
fn exchange(b: &Board, m: Move) -> i32 {
    const STEPS: [i32; 12] = [900, 600, 450, 300, 200, 80, 0, -80, -200, -300, -450, -900];
    STEPS.into_iter().find(|&s| see_ge(b, m, s)).unwrap_or(-950)
}

impl Mind {
    /// `calm` is the first impression, `pass` what remains if we do nothing.
    pub(super) fn candidates(&mut self, b: &Board, calm: i32, pass: Option<i32>, threat: Option<&Card>, reach: i32) -> Vec<Cand> {
        let us = b.us();
        let attacked = b.threats(us ^ 1);
        let floor = pass.unwrap_or(calm).min(calm);
        let mut out: Vec<Cand> = Vec::with_capacity(40);
        for &m in legal_moves(b).as_slice() {
            let after = After::of(b, m);
            let noisy = m.is_noisy();
            let cures = threat.is_none_or(|t| t.answers(m) || !t.holds(&after) || t.mask & touched(m) != 0);
            let mut why = if threat.is_some() && cures { Why::Repair } else { Why::Plan };
            let mut value = if cures { calm } else { floor };
            if threat.is_some() && !cures {
                why = Why::Idle;
                self.tally.by_threat += 1;
            }
            let menace = new_threat(b, &after, m);
            let check = after.gives_check(us);
            let risky = attacked >> m.to() & 1 != 0;
            let swap = if !self.parts.exchange {
                VALUE[b.captured_kind(m)]
            } else if noisy || risky {
                exchange(b, m)
            } else {
                0
            };
            value += square_gain(b, m) + menace.min(300) / 6 + 25 * check as i32;
            if swap > 0 {
                value += swap;
                why = Why::Chance;
            } else if swap < 0 {
                value = floor.min(value) + swap;
                why = Why::Loses;
                self.tally.by_exchange += 1;
            } else if check || noisy {
                why = Why::Chance;
                value += 15;
            }
            if piece_kind(b.piece_on(m.from())) == KING && !m.is_castle() && b.kinds[QUEEN] != 0 {
                value -= 30;
            } else if m.is_castle() {
                value += 40;
            }
            if self.parts.reuse {
                value += self.store.credit(b, m) * super::tune(18, 40.0) as i32 / 1024;
                if let Some(c) = self.store.answer(b, m, &after).filter(|c| c.depth as i32 + super::tune(19, 3.0) as i32 >= reach) {
                    let known = c.score + after.material(us) - c.material;
                    if known + 60 < value {
                        value = known;
                        why = Why::Known;
                        self.tally.by_reuse += 1;
                    }
                }
            }
            out.push(Cand { mv: m, value, child: u32::MAX, why, weight: 0.0 });
        }
        let top = out.iter().map(|c| c.value).max().unwrap_or(0);
        let mut sum = 0.0;
        for c in &mut out {
            c.weight = (((c.value - top).max(-1200)) as f32 / super::tune(3, 60.0)).exp();
            sum += c.weight;
        }
        for c in &mut out {
            c.weight /= sum;
        }
        out
    }
}

