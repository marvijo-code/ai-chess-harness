//! Transposition table. Three 10-byte entries share one 32-byte cluster, so a
//! probe touches one cache line. Words are relaxed atomics: a torn read can at
//! worst give a wrong hint, and hash moves are always checked for legality.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

use crate::types::*;

pub const UPPER: u8 = 1;
pub const LOWER: u8 = 2;
pub const EXACT: u8 = 3;

const SLOTS: usize = 3;
const AGES: u32 = 32;

/// Three data words, then one word with the three 16-bit key checks.
#[repr(C, align(32))]
struct Cluster([AtomicU64; 4]);

#[derive(Clone, Copy)]
pub struct Hit {
    pub mv: Move,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: u8,
    pub pv: bool,
}

pub struct Table {
    clusters: Vec<Cluster>,
    age: AtomicU8,
}

// Data word: move 16 | score 16 | eval 16 | depth 8 | bound 2, pv 1, age 5.
fn pack(h: &Hit, age: u32) -> u64 {
    let flags = h.bound as u64 | (h.pv as u64) << 2 | (age as u64) << 3;
    h.mv.0 as u64
        | (h.score as i16 as u16 as u64) << 16
        | (h.eval as i16 as u16 as u64) << 32
        | (h.depth as u8 as u64) << 48
        | flags << 56
}
fn unpack(d: u64) -> Hit {
    Hit {
        mv: Move(d as u16),
        score: (d >> 16) as i16 as i32,
        eval: (d >> 32) as i16 as i32,
        depth: (d >> 48) as u8 as i32,
        bound: (d >> 56) as u8 & 3,
        pv: d >> 58 & 1 != 0,
    }
}

/// Mate scores are stored as distance from this node, not from the root.
fn to_table(score: i32, ply: usize) -> i32 {
    match score {
        NO_SCORE => score,
        s if s >= MATE_BOUND => s + ply as i32,
        s if s <= -MATE_BOUND => s - ply as i32,
        s => s,
    }
}
fn from_table(score: i32, ply: usize) -> i32 {
    match score {
        NO_SCORE => score,
        s if s >= MATE_BOUND => s - ply as i32,
        s if s <= -MATE_BOUND => s + ply as i32,
        s => s,
    }
}

impl Table {
    pub fn new(mb: usize) -> Table {
        let count = (mb << 20) / std::mem::size_of::<Cluster>();
        let mut clusters = Vec::with_capacity(count);
        clusters.resize_with(count, || Cluster([const { AtomicU64::new(0) }; 4]));
        Table { clusters, age: AtomicU8::new(0) }
    }

    pub fn clear(&self) {
        for w in self.clusters.iter().flat_map(|c| &c.0) {
            w.store(0, Relaxed);
        }
        self.age.store(0, Relaxed);
    }

    pub fn next_search(&self) {
        self.age.store((self.age.load(Relaxed) + 1) % AGES as u8, Relaxed);
    }

    #[inline(always)]
    fn cluster(&self, key: u64) -> &Cluster {
        let i = (key as u128 * self.clusters.len() as u128 >> 64) as usize;
        unsafe { self.clusters.get_unchecked(i) }
    }

    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            _mm_prefetch::<_MM_HINT_T0>((self.cluster(key) as *const Cluster).cast());
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    pub fn probe(&self, key: u64, ply: usize) -> Option<Hit> {
        let c = self.cluster(key);
        let checks = c.0[SLOTS].load(Relaxed);
        for i in 0..SLOTS {
            if (checks >> (16 * i)) as u16 == key as u16 {
                let data = c.0[i].load(Relaxed);
                if data >> 56 & 3 != 0 {
                    let mut h = unpack(data);
                    h.score = from_table(h.score, ply);
                    return Some(h);
                }
            }
        }
        None
    }

    pub fn store(&self, key: u64, ply: usize, mut h: Hit) {
        let c = self.cluster(key);
        let checks = c.0[SLOTS].load(Relaxed);
        let age = self.age.load(Relaxed) as u32;
        let mut slot = 0;
        let mut worst = i32::MAX;
        for i in 0..SLOTS {
            let data = c.0[i].load(Relaxed);
            let old = unpack(data);
            let same = (checks >> (16 * i)) as u16 == key as u16;
            let old_age = (data >> 59) as u32;
            if old.bound != 0 && same {
                // Keep a deeper result of this search unless the new one is exact.
                if h.bound != EXACT && old_age == age && h.depth + 4 + 2 * h.pv as i32 <= old.depth {
                    return;
                }
                if h.mv == Move::NONE {
                    h.mv = old.mv;
                }
                slot = i;
                break;
            }
            let worth = if old.bound == 0 {
                -1000
            } else {
                old.depth - 8 * ((AGES + age - old_age) % AGES) as i32
            };
            if worth < worst {
                worst = worth;
                slot = i;
            }
        }
        h.score = to_table(h.score, ply);
        h.depth = h.depth.clamp(0, 255);
        c.0[slot].store(pack(&h, age), Relaxed);
        let shift = 16 * slot;
        c.0[SLOTS].store(checks & !(0xFFFF << shift) | (key & 0xFFFF) << shift, Relaxed);
    }

    /// Used share of the table, in permille.
    pub fn fill(&self) -> usize {
        let age = self.age.load(Relaxed) as u64;
        let sample = self.clusters.len().min(1000);
        let used = self.clusters[..sample]
            .iter()
            .flat_map(|c| &c.0[..SLOTS])
            .filter(|w| {
                let d = w.load(Relaxed);
                d >> 56 & 3 != 0 && d >> 59 == age
            })
            .count();
        used * 1000 / (sample * SLOTS).max(1)
    }
}
