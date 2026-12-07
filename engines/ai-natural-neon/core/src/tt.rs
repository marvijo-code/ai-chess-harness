use crate::types::{Move, MATE_BOUND};

pub const TT_EXACT: u8 = 0;
pub const TT_LOWER: u8 = 1;
pub const TT_UPPER: u8 = 2;
pub const EVAL_NONE: i16 = i16::MIN;

#[derive(Copy, Clone, Default)]
#[repr(C)]
pub struct TTEntry {
    pub key: u64,
    pub best_move: u32,
    pub score: i32,
    pub eval: i16,
    pub depth: i16,
    pub bound: u8,
    pub age: u8,
}

#[derive(Copy, Clone, Default)]
#[repr(C)]
pub struct TTBucket {
    pub entries: [TTEntry; 2],
}

pub struct TranspositionTable {
    buckets: Vec<TTBucket>,
    pub generation: u8,
}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let mb = mb.clamp(1, 2048);
        let bucket_size = std::mem::size_of::<TTBucket>();
        let target_bytes = mb * 1024 * 1024;
        let count = (target_bytes / bucket_size).max(1024);
        Self {
            buckets: vec![TTBucket::default(); count],
            generation: 0,
        }
    }

    pub fn clear(&mut self) {
        for b in &mut self.buckets {
            *b = TTBucket::default();
        }
        self.generation = 0;
    }

    pub fn new_search(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    #[inline(always)]
    fn bucket_index(&self, hash: u64) -> usize {
        ((hash as u128 * self.buckets.len() as u128) >> 64) as usize
    }

    #[inline(always)]
    pub fn probe(&self, hash: u64, ply: usize) -> Option<(Move, i32, i16, i16, u8)> {
        let idx = self.bucket_index(hash);
        let bucket = &self.buckets[idx];
        for e in &bucket.entries {
            if e.key == hash {
                let score = score_from_tt(e.score, ply);
                return Some((Move(e.best_move), score, e.eval, e.depth, e.bound));
            }
        }
        None
    }

    #[inline(always)]
    pub fn store(
        &mut self,
        hash: u64,
        best_move: Move,
        score: i32,
        eval: i16,
        depth: i16,
        bound: u8,
        ply: usize,
    ) {
        let idx = self.bucket_index(hash);
        let gen = self.generation;
        let bucket = &mut self.buckets[idx];
        let tt_score = score_to_tt(score, ply);

        // Update existing slot on key match
        for i in 0..2 {
            let e = &mut bucket.entries[i];
            if e.key == hash {
                let mv_raw = if best_move.is_none() {
                    e.best_move
                } else {
                    best_move.0
                };
                if e.age != gen || depth >= e.depth - 2 || bound == TT_EXACT {
                    e.best_move = mv_raw;
                    e.score = tt_score;
                    if eval != EVAL_NONE {
                        e.eval = eval;
                    }
                    e.depth = depth;
                    e.bound = bound;
                    e.age = gen;
                } else {
                    e.best_move = mv_raw;
                    if eval != EVAL_NONE && e.eval == EVAL_NONE {
                        e.eval = eval;
                    }
                }
                return;
            }
        }

        let new_entry = TTEntry {
            key: hash,
            best_move: best_move.0,
            score: tt_score,
            eval,
            depth,
            bound,
            age: gen,
        };

        // Slot 0 = depth-preferred (with demotion to slot 1); Slot 1 = always-replace
        let e0 = bucket.entries[0];
        if e0.key == 0 || e0.age != gen || depth >= e0.depth {
            if e0.key != 0 {
                bucket.entries[1] = e0;
            }
            bucket.entries[0] = new_entry;
        } else {
            bucket.entries[1] = new_entry;
        }
    }

    pub fn hashfull_permille(&self) -> usize {
        let sample_buckets = self.buckets.len().min(500);
        if sample_buckets == 0 {
            return 0;
        }
        let mut used = 0usize;
        for b in &self.buckets[..sample_buckets] {
            for e in &b.entries {
                if e.key != 0 && e.age == self.generation {
                    used += 1;
                }
            }
        }
        (used * 1000) / (sample_buckets * 2)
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
