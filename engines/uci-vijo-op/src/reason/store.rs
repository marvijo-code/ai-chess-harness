//! Keeps the cards and finds the one that still answers a move. Cards live for
//! the whole game unless `Persist` is off.

use super::card::{After, Card};
use crate::board::Board;
use crate::types::*;

pub struct Store {
    cards: Vec<Card>,
    /// How often a quiet move was the punishment on a card, by piece and square. At most 1024.
    credit: Vec<i32>,
}

fn slot(side: usize, m: Move) -> usize {
    side << 12 | m.from_to()
}

impl Store {
    pub fn new() -> Store {
        Store { cards: vec![Card::EMPTY; 1 << 13], credit: vec![0; 768] }
    }

    pub fn clear(&mut self) {
        self.cards.fill(Card::EMPTY);
        self.credit.fill(0);
    }

    /// The newest card wins unless it was proven much less deeply.
    pub fn keep(&mut self, c: Card) {
        let old = &mut self.cards[slot(c.side as usize, c.ask)];
        if old.len == 0 || c.depth + 2 >= old.depth {
            *old = c;
        } else {
            old.depth -= 1;
        }
    }

    /// Value of a move according to a card whose reason is undisturbed. No position is looked at.
    #[inline]
    pub fn answer(&self, b: &Board, m: Move, a: &After) -> Option<&Card> {
        let c = &self.cards[slot(b.us(), m)];
        (c.len > 0 && c.piece as usize == b.piece_on(m.from()) && c.ask == m && c.holds(a)).then_some(c)
    }

    fn nudge(&mut self, b: &Board, m: Move, by: i32) {
        let e = &mut self.credit[b.piece_on(m.from()) * 64 + m.to()];
        *e += by - *e * by.abs() / 1024;
    }
    /// This quiet move punished something, after `reach` plies of proof.
    pub fn praise(&mut self, b: &Board, m: Move, reach: i32) {
        self.nudge(b, m, (24 * reach).min(200));
    }
    pub fn blame(&mut self, b: &Board, m: Move, reach: i32) {
        if !m.is_noisy() {
            self.nudge(b, m, -(24 * reach).min(200));
        }
    }
    pub fn credit(&self, b: &Board, m: Move) -> i32 {
        self.credit[b.piece_on(m.from()) * 64 + m.to()]
    }

    pub fn len(&self) -> usize {
        self.cards.iter().filter(|c| c.len > 0).count()
    }
}
