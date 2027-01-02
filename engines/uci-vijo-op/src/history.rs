//! Move-ordering memory: which moves worked before, in which context.

use crate::board::Board;
use crate::types::*;

const LIMIT: i32 = 16384;
const PAWN_SLOTS: usize = 512;
const CORR_SLOTS: usize = 16384;
const CORR_LIMIT: i32 = 1024;
/// piece * 64 + square; the extra row means "no previous move".
pub const NO_CONT: usize = 768;
const CONT_ROWS: usize = 769;

pub struct History {
    /// [side][from attacked][to attacked][from-to]
    quiet: [[[[i16; 4096]; 2]; 2]; 2],
    /// [piece-to][captured kind]
    capture: [[i16; 7]; 768],
    /// [previous piece-to][piece-to]
    cont: [[i16; 768]; CONT_ROWS],
    /// [pawn structure][piece-to]
    pawn: [[i16; 768]; PAWN_SLOTS],
    /// Best known reply to a move.
    counter: [Move; CONT_ROWS],
    corr_pawn: [[i16; CORR_SLOTS]; 2],
    corr_side: [[[i16; CORR_SLOTS]; 2]; 2],
    corr_cont: [[i16; 768]; CONT_ROWS],
}

#[inline(always)]
fn nudge(entry: &mut i16, bonus: i32) {
    let old = *entry as i32;
    *entry = (old + bonus - old * bonus.abs() / LIMIT) as i16;
}

/// What the search knows about a quiet move's surroundings.
#[derive(Clone, Copy)]
pub struct Context {
    /// Squares the opponent attacks.
    pub threats: u64,
    /// piece-to of the moves 1, 2, 4 and 6 plies ago.
    pub prev: [usize; 4],
}

#[inline(always)]
pub fn piece_to(b: &Board, m: Move) -> usize {
    b.piece_on(m.from()) * 64 + m.to()
}

impl History {
    pub fn new() -> Box<History> {
        // All fields are plain integers, and the struct is too big for the stack.
        unsafe { Box::new_zeroed().assume_init() }
    }

    pub fn clear(&mut self) {
        unsafe { std::ptr::write_bytes(self as *mut History, 0, 1) }
    }

    #[inline(always)]
    fn quiet_slot(&mut self, b: &Board, c: &Context, m: Move) -> &mut i16 {
        let from = (c.threats >> m.from() & 1) as usize;
        let to = (c.threats >> m.to() & 1) as usize;
        &mut self.quiet[b.us()][from][to][m.from_to()]
    }

    /// Main + continuation history: how good this quiet move has been.
    pub fn quiet_score(&mut self, b: &Board, c: &Context, m: Move) -> i32 {
        let pt = piece_to(b, m);
        *self.quiet_slot(b, c, m) as i32
            + self.cont[c.prev[0]][pt] as i32
            + self.cont[c.prev[1]][pt] as i32
            + self.cont[c.prev[2]][pt] as i32 / 2
    }

    pub fn pawn_score(&self, b: &Board, m: Move) -> i32 {
        self.pawn[b.pawn_key as usize % PAWN_SLOTS][piece_to(b, m)] as i32
    }

    pub fn update_quiet(&mut self, b: &Board, c: &Context, m: Move, bonus: i32) {
        let pt = piece_to(b, m);
        nudge(self.quiet_slot(b, c, m), bonus);
        nudge(&mut self.pawn[b.pawn_key as usize % PAWN_SLOTS][pt], bonus);
        self.update_cont(c, pt, bonus);
    }

    pub fn update_cont(&mut self, c: &Context, pt: usize, bonus: i32) {
        for (i, &row) in c.prev.iter().enumerate() {
            if row != NO_CONT {
                nudge(&mut self.cont[row][pt], if i == 3 { bonus / 2 } else { bonus });
            }
        }
    }

    pub fn capture_score(&self, b: &Board, m: Move) -> i32 {
        self.capture[piece_to(b, m)][b.captured_kind(m)] as i32
    }

    pub fn update_capture(&mut self, b: &Board, m: Move, bonus: i32) {
        nudge(&mut self.capture[piece_to(b, m)][b.captured_kind(m)], bonus);
    }

    pub fn counter(&self, prev: usize) -> Move {
        self.counter[prev]
    }
    pub fn set_counter(&mut self, prev: usize, m: Move) {
        if prev != NO_CONT {
            self.counter[prev] = m;
        }
    }

    /// Learned gap between the static evaluation and search results, in
    /// centipawns, for positions that look like this one.
    pub fn correction(&self, b: &Board, c: &Context) -> i32 {
        let us = b.us();
        let side = |color: usize| {
            self.corr_side[us][color][b.side_keys[color] as usize % CORR_SLOTS] as i32
        };
        let sum = 2 * self.corr_pawn[us][b.pawn_key as usize % CORR_SLOTS] as i32
            + 2 * (side(0) + side(1))
            + if c.prev[0] < NO_CONT { 2 * self.corr_cont[c.prev[1]][c.prev[0]] as i32 } else { 0 };
        sum / crate::knobs::learn_gap()
    }

    pub fn update_correction(&mut self, b: &Board, c: &Context, diff: i32, depth: i32) {
        let bonus = (diff * depth / 8).clamp(-CORR_LIMIT / 4, CORR_LIMIT / 4);
        let add = |e: &mut i16| {
            let old = *e as i32;
            *e = (old + bonus - old * bonus.abs() / CORR_LIMIT) as i16;
        };
        let us = b.us();
        add(&mut self.corr_pawn[us][b.pawn_key as usize % CORR_SLOTS]);
        for color in 0..2 {
            add(&mut self.corr_side[us][color][b.side_keys[color] as usize % CORR_SLOTS]);
        }
        if c.prev[0] < NO_CONT {
            add(&mut self.corr_cont[c.prev[1]][c.prev[0]]);
        }
    }
}
