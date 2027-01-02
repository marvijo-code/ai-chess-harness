//! Small neural network evaluation, net format v1.
//!
//! 768 inputs per side -> 256 hidden units per side (SCReLU) -> 8 output
//! buckets. Inputs are seen from each side and mirrored so that the side's own
//! king is always on files a-d. The hidden sums ("accumulator") are updated
//! move by move instead of being rebuilt.

use crate::attacks::pop;
use crate::board::Board;
use crate::types::*;

pub const INPUTS: usize = 768;
pub const HIDDEN: usize = 256;
pub const BUCKETS: usize = 8;
const QA: i32 = 255;
const QB: i32 = 64;
const SCALE: i64 = 400;

/// Exact file size: 401,936 bytes, no header and no padding.
pub const NET_BYTES: usize = 2 * (INPUTS * HIDDEN + HIDDEN + BUCKETS * 2 * HIDDEN + BUCKETS);

#[derive(Clone)]
#[repr(C, align(64))]
pub struct Half([i16; HIDDEN]);

#[repr(C, align(64))]
pub struct Network {
    features: [Half; INPUTS],
    bias: Half,
    output: [[Half; 2]; BUCKETS],
    output_bias: [i16; BUCKETS],
    /// All output weights are small enough for 16-bit products.
    narrow: bool,
}

impl Network {
    pub fn from_bytes(data: &[u8]) -> Result<Box<Network>, String> {
        if data.len() != NET_BYTES {
            return Err(format!("net file has {} bytes, format v1 needs {NET_BYTES}", data.len()));
        }
        // Zero is a valid value for every field, and the struct is large.
        let mut net: Box<Network> = unsafe { Box::new_zeroed().assume_init() };
        let mut words = data.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]));
        let mut fill = |dst: &mut [i16]| dst.iter_mut().for_each(|d| *d = words.next().unwrap());
        net.features.iter_mut().for_each(|f| fill(&mut f.0));
        fill(&mut net.bias.0);
        net.output.iter_mut().flatten().for_each(|h| fill(&mut h.0));
        fill(&mut net.output_bias);
        net.narrow = net.output.iter().flatten().all(|h| h.0.iter().all(|w| (-128..=128).contains(w)));
        Ok(net)
    }

    /// Turns hidden sums into a score for the side to move.
    fn output(&self, own: &Half, other: &Half, pieces: u32) -> i32 {
        let bucket = ((pieces as usize).saturating_sub(2) / 4).min(BUCKETS - 1);
        let w = &self.output[bucket];
        let sum = self.activate(own, &w[0]) + self.activate(other, &w[1]);
        self.finish(sum, bucket)
    }

    fn finish(&self, sum: i64, bucket: usize) -> i32 {
        let value = sum / QA as i64 + self.output_bias[bucket] as i64;
        (value * SCALE / (QA * QB) as i64) as i32
    }

    fn activate(&self, acc: &Half, weights: &Half) -> i64 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if self.narrow {
            return unsafe { activate_avx2(acc, weights) };
        }
        activate_scalar(acc, weights)
    }

    /// Plain reference: rebuilds both halves and uses no vector code.
    pub fn evaluate_reference(&self, b: &Board) -> i32 {
        let us = b.us();
        let mut sum = 0;
        let bucket = ((b.occ().count_ones() as usize).saturating_sub(2) / 4).min(BUCKETS - 1);
        for (i, side) in [us, us ^ 1].into_iter().enumerate() {
            let mut acc = self.bias.clone();
            for sq in 0..64 {
                let piece = b.piece_on(sq);
                if piece != NO_PIECE {
                    let f = &self.features[feature(side, mirror(b, side), piece, sq)];
                    for k in 0..HIDDEN {
                        acc.0[k] = acc.0[k].wrapping_add(f.0[k]);
                    }
                }
            }
            sum += activate_scalar(&acc, &self.output[bucket][i]);
        }
        self.finish(sum, bucket)
    }
}

/// Sum of clamp(x, 0, 255)^2 * w.
fn activate_scalar(acc: &Half, weights: &Half) -> i64 {
    acc.0
        .iter()
        .zip(&weights.0)
        .map(|(&x, &w)| {
            let v = (x as i32).clamp(0, QA) as i64;
            v * v * w as i64
        })
        .sum()
}

/// Same sum. v * w fits 16 bits because |w| <= 128 (checked at load).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
unsafe fn activate_avx2(acc: &Half, weights: &Half) -> i64 {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let top = _mm256_set1_epi16(QA as i16);
    let mut sum = zero;
    for i in (0..HIDDEN).step_by(16) {
        let x = _mm256_load_si256(acc.0.as_ptr().add(i).cast());
        let w = _mm256_load_si256(weights.0.as_ptr().add(i).cast());
        let v = _mm256_min_epi16(_mm256_max_epi16(x, zero), top);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_mullo_epi16(v, w), v));
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum);
    lanes.iter().map(|&x| x as i64).sum()
}

/// Does this side see the board mirrored (own king on files e-h)?
#[inline(always)]
fn mirror(b: &Board, side: usize) -> bool {
    b.king_sq(side) & 4 != 0
}

#[inline(always)]
fn feature(side: usize, mirrored: bool, piece: usize, sq: usize) -> usize {
    let flip = if side == BLACK { 56 } else { 0 } ^ if mirrored { 7 } else { 0 };
    let other = (piece_color(piece) != side) as usize;
    other * 384 + piece_kind(piece) * 64 + (sq ^ flip)
}

/// One ply of the accumulator: the sums plus the change that led here.
#[derive(Clone)]
struct Entry {
    half: [Half; 2],
    ready: [bool; 2],
    mirrored: [bool; 2],
    added: [(u8, u8); 2],
    removed: [(u8, u8); 2],
    n_added: u8,
    n_removed: u8,
}

pub struct Accumulator {
    stack: Vec<Entry>,
    top: usize,
}

impl Accumulator {
    pub fn new() -> Accumulator {
        let entry = Entry {
            half: [Half([0; HIDDEN]), Half([0; HIDDEN])],
            ready: [false; 2],
            mirrored: [false; 2],
            added: [(0, 0); 2],
            removed: [(0, 0); 2],
            n_added: 0,
            n_removed: 0,
        };
        Accumulator { stack: vec![entry; MAX_PLY + 8], top: 0 }
    }

    /// Starts again from a new root position.
    pub fn reset(&mut self, b: &Board) {
        self.top = 0;
        self.stack[0].ready = [false; 2];
        self.stack[0].mirrored = [mirror(b, 0), mirror(b, 1)];
    }

    /// Records a move. The sums themselves are worked out only when needed.
    #[inline]
    pub fn push(&mut self, before: &Board, m: Move) {
        self.top += 1;
        let old = self.stack[self.top - 1].mirrored;
        let e = &mut self.stack[self.top];
        e.ready = [false; 2];
        e.mirrored = old;
        e.n_added = 0;
        e.n_removed = 0;
        if m == Move::NONE {
            return;
        }
        let (from, to) = (m.from(), m.to());
        let us = before.us();
        let piece = before.piece_on(from);
        let placed = if m.is_promotion() { us * 6 + m.promo_kind() } else { piece };
        e.removed[0] = (piece as u8, from as u8);
        e.added[0] = (placed as u8, to as u8);
        e.n_added = 1;
        e.n_removed = 1;
        if m.is_capture() {
            let sq = if m.flag() == EN_PASSANT { to ^ 8 } else { to };
            e.removed[1] = (before.piece_on(sq) as u8, sq as u8);
            e.n_removed = 2;
        } else if m.is_castle() {
            let rook = (us * 6 + ROOK) as u8;
            let (rf, rt) = if m.flag() == CASTLE_K { (to + 1, to - 1) } else { (to - 2, to + 1) };
            e.removed[1] = (rook, rf as u8);
            e.added[1] = (rook, rt as u8);
            e.n_added = 2;
            e.n_removed = 2;
        }
        if piece_kind(piece) == KING {
            e.mirrored[us] = to & 4 != 0;
        }
    }

    #[inline(always)]
    pub fn pop(&mut self) {
        self.top -= 1;
    }

    pub fn evaluate(&mut self, net: &Network, b: &Board) -> i32 {
        self.prepare(net, b, WHITE);
        self.prepare(net, b, BLACK);
        let e = &self.stack[self.top];
        net.output(&e.half[b.us()], &e.half[b.us() ^ 1], b.occ().count_ones())
    }

    /// Brings one half up to date, from the nearest finished ply if the king
    /// has stayed on the same half of the board since, else from scratch.
    fn prepare(&mut self, net: &Network, b: &Board, side: usize) {
        let view = self.stack[self.top].mirrored[side];
        let mut base = self.top;
        while !self.stack[base].ready[side] {
            if base == 0 || self.stack[base - 1].mirrored[side] != view {
                return self.refresh(net, b, side);
            }
            base -= 1;
        }
        for ply in base + 1..=self.top {
            let (done, rest) = self.stack.split_at_mut(ply);
            let src = &done[ply - 1].half[side];
            let e = &mut rest[0];
            let at = |(piece, sq): (u8, u8)| &net.features[feature(side, view, piece as usize, sq as usize)];
            let dst = &mut e.half[side];
            match (e.n_added, e.n_removed) {
                (0, _) => dst.0 = src.0,
                (1, 1) => {
                    let (a, r) = (at(e.added[0]), at(e.removed[0]));
                    for k in 0..HIDDEN {
                        dst.0[k] = src.0[k].wrapping_add(a.0[k]).wrapping_sub(r.0[k]);
                    }
                }
                (1, _) => {
                    let (a, r, q) = (at(e.added[0]), at(e.removed[0]), at(e.removed[1]));
                    for k in 0..HIDDEN {
                        dst.0[k] = src.0[k].wrapping_add(a.0[k]).wrapping_sub(r.0[k]).wrapping_sub(q.0[k]);
                    }
                }
                _ => {
                    let (a, c) = (at(e.added[0]), at(e.added[1]));
                    let (r, q) = (at(e.removed[0]), at(e.removed[1]));
                    for k in 0..HIDDEN {
                        dst.0[k] = src.0[k]
                            .wrapping_add(a.0[k])
                            .wrapping_add(c.0[k])
                            .wrapping_sub(r.0[k])
                            .wrapping_sub(q.0[k]);
                    }
                }
            }
            e.ready[side] = true;
        }
    }

    fn refresh(&mut self, net: &Network, b: &Board, side: usize) {
        let e = &mut self.stack[self.top];
        let view = e.mirrored[side];
        debug_assert_eq!(view, mirror(b, side));
        let dst = &mut e.half[side];
        dst.0 = net.bias.0;
        let mut bb = b.occ();
        while bb != 0 {
            let sq = pop(&mut bb);
            let f = &net.features[feature(side, view, b.piece_on(sq), sq)];
            for k in 0..HIDDEN {
                dst.0[k] = dst.0[k].wrapping_add(f.0[k]);
            }
        }
        e.ready[side] = true;
    }
}
