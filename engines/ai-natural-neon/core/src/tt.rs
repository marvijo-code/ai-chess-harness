use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use crate::types::{Move, MATE_BOUND};

pub const TT_EXACT: u8 = 0;
pub const TT_LOWER: u8 = 1;
pub const TT_UPPER: u8 = 2;
pub const EVAL_NONE: i16 = i16::MIN;

#[repr(C)]
pub struct TTEntry {
    pub key_xor_data: AtomicU64,
    pub data: AtomicU64,
}

impl Default for TTEntry {
    fn default() -> Self {
        Self {
            key_xor_data: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }
}

#[repr(C)]
#[derive(Default)]
pub struct TTBucket {
    pub entries: [TTEntry; 2],
}

pub struct TranspositionTable {
    buckets: Vec<TTBucket>,
    generation: AtomicU8,
}

#[inline(always)]
fn pack_data(best_move: u32, score: i32, eval: i16, depth: i16, bound: u8, age: u8) -> u64 {
    let m = (best_move as u64) & 0x1_FFFF;
    let s = ((score.clamp(-131_000, 131_000) + 131_072) as u64) & 0x3_FFFF;
    let e = (eval as u16) as u64;
    let d = (depth.clamp(0, 127) as u64) & 0x7F;
    let b = (bound as u64) & 3;
    let a = (age as u64) & 15;
    m | (s << 17) | (e << 35) | (d << 51) | (b << 58) | (a << 60)
}

#[inline(always)]
fn unpack_data(data: u64) -> (Move, i32, i16, i16, u8, u8) {
    let mv = Move((data & 0x1_FFFF) as u32);
    let score = (((data >> 17) & 0x3_FFFF) as i32) - 131_072;
    let eval = ((data >> 35) & 0xFFFF) as u16 as i16;
    let depth = ((data >> 51) & 0x7F) as i16;
    let bound = ((data >> 58) & 3) as u8;
    let age = ((data >> 60) & 15) as u8;
    (mv, score, eval, depth, bound, age)
}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let mb = mb.clamp(1, 2048);
        let bucket_size = std::mem::size_of::<TTBucket>();
        let target_bytes = mb * 1024 * 1024;
        let count = (target_bytes / bucket_size).max(1024);
        let mut buckets = Vec::with_capacity(count);
        buckets.resize_with(count, TTBucket::default);
        Self {
            buckets,
            generation: AtomicU8::new(0),
        }
    }

    pub fn clear(&self) {
        for b in &self.buckets {
            for e in &b.entries {
                e.key_xor_data.store(0, Ordering::Relaxed);
                e.data.store(0, Ordering::Relaxed);
            }
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    pub fn new_search(&self) {
        let cur = self.generation.load(Ordering::Relaxed);
        self.generation.store(cur.wrapping_add(1) & 15, Ordering::Relaxed);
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
            let d = e.data.load(Ordering::Relaxed);
            if d == 0 {
                continue;
            }
            let k = e.key_xor_data.load(Ordering::Relaxed);
            if (k ^ d) == hash {
                let (mv, raw_score, eval, depth, bound, _) = unpack_data(d);
                let score = score_from_tt(raw_score, ply);
                return Some((mv, score, eval, depth, bound));
            }
        }
        None
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        hash: u64,
        best_move: Move,
        score: i32,
        eval: i16,
        depth: i16,
        bound: u8,
        ply: usize,
    ) {
        let idx = self.bucket_index(hash);
        let gen = self.generation.load(Ordering::Relaxed) & 15;
        let bucket = &self.buckets[idx];
        let tt_score = score_to_tt(score, ply);

        // Check for existing key match in either slot
        for i in 0..2 {
            let e = &bucket.entries[i];
            let old_d = e.data.load(Ordering::Relaxed);
            if old_d == 0 {
                continue;
            }
            let old_k = e.key_xor_data.load(Ordering::Relaxed);
            if (old_k ^ old_d) == hash {
                let (old_mv, old_score, old_eval, old_depth, old_bound, old_age) =
                    unpack_data(old_d);
                let mv_raw = if best_move.is_none() {
                    old_mv.0
                } else {
                    best_move.0
                };
                let new_data = if old_age != gen || depth >= old_depth - 2 || bound == TT_EXACT {
                    let final_eval = if eval != EVAL_NONE { eval } else { old_eval };
                    pack_data(mv_raw, tt_score, final_eval, depth, bound, gen)
                } else {
                    let final_eval = if eval != EVAL_NONE && old_eval == EVAL_NONE {
                        eval
                    } else {
                        old_eval
                    };
                    pack_data(mv_raw, old_score, final_eval, old_depth, old_bound, old_age)
                };
                e.key_xor_data.store(hash ^ new_data, Ordering::Relaxed);
                e.data.store(new_data, Ordering::Relaxed);
                return;
            }
        }

        let new_data = pack_data(best_move.0, tt_score, eval, depth, bound, gen);

        // Slot 0 = depth-preferred (demote to slot 1); Slot 1 = always-replace
        let d0 = bucket.entries[0].data.load(Ordering::Relaxed);
        if d0 == 0 {
            bucket.entries[0]
                .key_xor_data
                .store(hash ^ new_data, Ordering::Relaxed);
            bucket.entries[0].data.store(new_data, Ordering::Relaxed);
            return;
        }
        let k0 = bucket.entries[0].key_xor_data.load(Ordering::Relaxed);
        let (_, _, _, e0_depth, _, e0_age) = unpack_data(d0);
        if e0_age != gen || depth >= e0_depth {
            let orig_key0 = k0 ^ d0;
            bucket.entries[1]
                .key_xor_data
                .store(orig_key0 ^ d0, Ordering::Relaxed);
            bucket.entries[1].data.store(d0, Ordering::Relaxed);
            bucket.entries[0]
                .key_xor_data
                .store(hash ^ new_data, Ordering::Relaxed);
            bucket.entries[0].data.store(new_data, Ordering::Relaxed);
        } else {
            bucket.entries[1]
                .key_xor_data
                .store(hash ^ new_data, Ordering::Relaxed);
            bucket.entries[1].data.store(new_data, Ordering::Relaxed);
        }
    }

    pub fn hashfull_permille(&self) -> usize {
        let sample_buckets = self.buckets.len().min(500);
        if sample_buckets == 0 {
            return 0;
        }
        let gen = self.generation.load(Ordering::Relaxed) & 15;
        let mut used = 0usize;
        for b in &self.buckets[..sample_buckets] {
            for e in &b.entries {
                let d = e.data.load(Ordering::Relaxed);
                if d != 0 {
                    let (_, _, _, _, _, age) = unpack_data(d);
                    if age == gen {
                        used += 1;
                    }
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
