//! The reason engine. It asks "what is wrong with this move?", keeps the answer
//! as a card, and lets the cards choose which moves deserve the next question.
//! It is not a full-width search: see METHOD.md.
//!
//! card      the reason: squares, guards, cost, punishing line
//! store     keeps cards for the whole game and finds the ones that still hold
//! builder   the small local check that answers one question
//! repair    candidate moves, generated from cards
//! agenda    the tree of questions and the choice of the next one
//! explain   the sentence, built from the deciding card

mod agenda;
mod builder;
mod card;
mod explain;
mod repair;
mod store;

use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;
use std::time::Instant;

use crate::board::Board;
use crate::movegen::legal_moves;
use crate::search::{Limits, Shared};
use crate::types::*;
use store::Store;

/// Every part can be switched off over UCI, so its gain can be measured alone.
#[derive(Clone, Copy, PartialEq)]
pub struct Parts {
    /// Ask "what if we do nothing?" and answer idle moves from that card.
    pub threat: bool,
    /// Generate moves that disturb the threat. Off: treat them like any quiet move.
    pub repair: bool,
    /// Answer a move from a card of an earlier position.
    pub reuse: bool,
    /// Answer moves that lose the exchange where they land.
    pub exchange: bool,
    /// Spend on the question that can change the choice. Off: spread evenly.
    pub agenda: bool,
    /// Cards survive from move to move in the game.
    pub persist: bool,
    /// Print the sentence.
    pub explain: bool,
}

impl Default for Parts {
    fn default() -> Parts {
        Parts { threat: true, repair: true, reuse: true, exchange: true, agenda: true, persist: true, explain: true }
    }
}

impl Parts {
    pub const NAMES: [&'static str; 7] = ["Threat", "Repair", "Reuse", "Exchange", "Agenda", "Persist", "Explain"];

    pub fn get(&mut self, name: &str) -> Option<&mut bool> {
        Some(match name.to_ascii_lowercase().as_str() {
            "threat" => &mut self.threat,
            "repair" => &mut self.repair,
            "reuse" => &mut self.reuse,
            "exchange" => &mut self.exchange,
            "agenda" => &mut self.agenda,
            "persist" => &mut self.persist,
            "explain" => &mut self.explain,
            _ => return None,
        })
    }
}

/// How often a question was asked, and how often a card answered instead.
#[derive(Clone, Copy, Default)]
pub struct Tally {
    pub questions: u64,
    pub by_threat: u64,
    pub by_reuse: u64,
    pub by_exchange: u64,
}

pub struct Mind {
    pub parts: Parts,
    pub tally: Tally,
    shared: Arc<Shared>,
    store: Store,
    /// Keys of every position before the current one, game history included.
    keys: Vec<u64>,
    /// How many of them belong to the game.
    game: usize,
    limits: Limits,
    start: Instant,
    nodes: u64,
    stopped: bool,
    /// Piece and square of the move that led to the position in question.
    came_by: usize,
}

impl Mind {
    pub fn new(shared: Arc<Shared>) -> Mind {
        Mind {
            parts: Parts::default(),
            tally: Tally::default(),
            shared,
            store: Store::new(),
            keys: Vec::with_capacity(1024),
            game: 0,
            limits: Limits::default(),
            start: Instant::now(),
            nodes: 0,
            stopped: false,
            came_by: 768,
        }
    }

    pub fn set_shared(&mut self, shared: Arc<Shared>) {
        self.shared = shared;
    }

    pub fn clear(&mut self) {
        self.store.clear();
    }

    /// Every position looked at is made here, and nowhere else, so the count is honest.
    #[inline(always)]
    fn look(&mut self, b: &Board, m: Move) -> Board {
        self.nodes += 1;
        if self.limits.nodes.is_some_and(|n| self.nodes >= n) {
            self.stopped = true;
        } else if self.nodes & 255 == 0 {
            let late = self.limits.hard.is_some_and(|h| self.start.elapsed() >= h);
            self.stopped |= late || self.shared.stop.load(Relaxed);
        }
        let child = if m == Move::NONE { b.make_null() } else { b.make(m) };
        self.shared.table.prefetch(child.key);
        child
    }

    /// Repetition, 50 moves, or too little material. `keys` ends with the parent's key.
    fn is_draw(&self, b: &Board) -> bool {
        if b.halfmove >= 100 && (!b.in_check() || !legal_moves(b).as_slice().is_empty()) {
            return true;
        }
        if b.insufficient_material() {
            return true;
        }
        let reach = (b.halfmove.min(b.since_null) as usize).min(self.keys.len());
        let mut seen = 0;
        for back in (4..=reach).step_by(2) {
            let at = self.keys.len() - back;
            if self.keys[at] == b.key {
                seen += 1;
                if at > self.game || seen == 2 {
                    return true;
                }
            }
        }
        false
    }
}

/// Measuring aid: numbers from VIJO_TUNE replace the defaults. Removed before release.
pub static TUNE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
pub fn tune(i: usize, default: f32) -> f32 {
    let v = TUNE.get_or_init(|| {
        std::env::var("VIJO_TUNE").unwrap_or_default().split(',').map(|x| x.parse().unwrap_or(f32::NAN)).collect()
    });
    v.get(i).copied().filter(|x| !x.is_nan()).unwrap_or(default)
}
