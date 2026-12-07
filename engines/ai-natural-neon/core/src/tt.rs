use crate::types::{Move, MATE_BOUND};

pub const TT_EXACT: u8 = 0;
pub const TT_LOWER: u8 = 1;
pub const TT_UPPER: u8 = 2;

#[derive(Copy, Clone, Default)]
#[repr(C)]
pub struct TTEntry {
    pub key: u64,
    pub best_move: u32,
    pub score: i32,
    pub depth: i16,
    pub bound: u8,
    pub age: u8,
}

pub struct TranspositionTable {
    entries: Vec<TTEntry>,
    mask: usize,
    pub generation: u8,
}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let mb = mb.clamp(1, 2048);
        let entry_size = std::mem::size_of::<TTEntry>();
        let target_bytes = mb * 1024 * 1024;
        let mut count = (target_bytes / entry_size).next_power_of_two();
        if count * entry_size > target_bytes && count > 1024 {
            count >>= 1;
        }
        count = count.max(1024);
        Self {
            entries: vec![TTEntry::default(); count],
            mask: count - 1,
            generation: 0,
        }
    }

    pub fn clear(&mut self) {
        for e in &mut self.entries {
            *e = TTEntry::default();
        }
        self.generation = 0;
    }

    pub fn new_search(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    #[inline(always)]
    pub fn probe(&self, hash: u64, ply: usize) -> Option<(Move, i32, i16, u8)> {
        let idx = (hash as usize) & self.mask;
        let e = self.entries[idx];
        if e.key != hash {
            return None;
        }
        let score = score_from_tt(e.score, ply);
        Some((Move(e.best_move), score, e.depth, e.bound))
    }

    #[inline(always)]
    pub fn store(&mut self, hash: u64, best_move: Move, score: i32, depth: i16, bound: u8, ply: usize) {
        let idx = (hash as usize) & self.mask;
        let existing = self.entries[idx];
        let replace = existing.key == 0
            || existing.key == hash
            || existing.age != self.generation
            || depth >= existing.depth
            || bound == TT_EXACT;
        if replace {
            let mv_raw = if best_move.is_none() && existing.key == hash {
                existing.best_move
            } else {
                best_move.0
            };
            self.entries[idx] = TTEntry {
                key: hash,
                best_move: mv_raw,
                score: score_to_tt(score, ply),
                depth,
                bound,
                age: self.generation,
            };
        }
    }

    pub fn hashfull_permille(&self) -> usize {
        let sample = self.entries.len().min(1000);
        if sample == 0 {
            return 0;
        }
        let used = self.entries[..sample]
            .iter()
            .filter(|e| e.key != 0 && e.age == self.generation)
            .count();
        (used * 1000) / sample
    }
}

#[inline(always)]
fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score > MATE_BOUND {
        score + ply as i32
    } else if score < -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

#[inline(always)]
fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score > MATE_BOUND {
        score - ply as i32
    } else if score < -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}
