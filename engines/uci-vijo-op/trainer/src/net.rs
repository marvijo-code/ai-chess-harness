//! The network: float maths for training, integer maths for the exported file.

use crate::data::Rec;
use sfbinpack::chess::{color::Color, coords::Square, piecetype::PieceType, position::Position};
use std::arch::x86_64::*;

pub const INPUTS: usize = 768;
pub const HIDDEN: usize = 256;
pub const BUCKETS: usize = 8;
pub const FT_BIAS: usize = INPUTS * HIDDEN;
pub const OUT: usize = FT_BIAS + HIDDEN;
pub const OUT_BIAS: usize = OUT + BUCKETS * 2 * HIDDEN;
pub const PARAMS: usize = OUT_BIAS + BUCKETS;
pub const NET_BYTES: usize = PARAMS * 2;

pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: f32 = 400.0;
/// Keeps every quantised value, and 255 * output weight, inside i16.
pub const CLIP: f32 = 1.98;
/// Share of the search score in the target. The rest is the game result.
pub const SCORE_SHARE: f32 = 0.75;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f32; 16]);

/// Cache-line aligned f32 array.
pub struct Floats(Vec<Line>, usize);

impl Floats {
    pub fn zeros(n: usize) -> Self {
        Floats(vec![Line([0.0; 16]); n.div_ceil(16)], n)
    }
}
impl std::ops::Deref for Floats {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        // SAFETY: Line is 16 plain f32 without padding and the Vec holds at least self.1 floats.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.1) }
    }
}
impl std::ops::DerefMut for Floats {
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as above, and self is borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.1) }
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn target(r: &Rec) -> f32 {
    SCORE_SHARE * sigmoid(r.score as f32 / SCALE)
        + (1.0 - SCORE_SHARE) * (r.result as f32 + 1.0) * 0.5
}

/// Sums bias and the active weight rows, 64 values at a time so they stay in registers.
#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate(p: *const f32, feats: &[u16], acc: *mut f32) {
    for block in 0..HIDDEN / 64 {
        let base = block * 64;
        let mut r = [_mm256_setzero_ps(); 8];
        for (k, v) in r.iter_mut().enumerate() {
            *v = _mm256_load_ps(p.add(FT_BIAS + base + k * 8));
        }
        for &f in feats {
            let row = p.add(f as usize * HIDDEN + base);
            for (k, v) in r.iter_mut().enumerate() {
                *v = _mm256_add_ps(*v, _mm256_load_ps(row.add(k * 8)));
            }
        }
        for (k, v) in r.iter().enumerate() {
            _mm256_store_ps(acc.add(base + k * 8), *v);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn output(p: *const f32, acc: *const f32, bucket: usize) -> f32 {
    let w = p.add(OUT + bucket * 2 * HIDDEN);
    let (zero, one) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
    let mut s = [_mm256_setzero_ps(); 4];
    for i in (0..2 * HIDDEN).step_by(32) {
        for (k, v) in s.iter_mut().enumerate() {
            let a = _mm256_load_ps(acc.add(i + k * 8));
            let a = _mm256_min_ps(_mm256_max_ps(a, zero), one);
            let aw = _mm256_mul_ps(a, _mm256_load_ps(w.add(i + k * 8)));
            *v = _mm256_fmadd_ps(aw, a, *v);
        }
    }
    let t = _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3]));
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), t);
    lanes.iter().sum::<f32>() + *p.add(OUT_BIAS + bucket)
}

/// Float outputs (multiply by 400 for the engine's score unit).
pub fn forward(p: &Floats, r: &Rec) -> f32 {
    assert!(p.len() == PARAMS);
    let (mut own, mut opp) = ([0u16; 32], [0u16; 32]);
    let n = r.features(&mut own, &mut opp);
    let mut acc = Floats::zeros(2 * HIDDEN);
    // SAFETY: main() checks AVX2 and FMA. Inputs are below 768 by construction and
    // both arrays are 64-byte aligned and long enough.
    unsafe {
        accumulate(p.as_ptr(), &own[..n], acc.as_mut_ptr());
        accumulate(p.as_ptr(), &opp[..n], acc.as_mut_ptr().add(HIDDEN));
        output(p.as_ptr(), acc.as_ptr(), (n - 2) / 4)
    }
}

pub fn loss(p: &Floats, recs: &[Rec]) -> f64 {
    recs.iter().map(|r| (sigmoid(forward(p, r)) - target(r)).powi(2) as f64).sum()
}

/// Adds the gradient of the summed squared error to `g` and returns that sum.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn backward(p: &Floats, g: &mut Floats, recs: &[Rec]) -> f64 {
    assert!(p.len() == PARAMS && g.len() == PARAMS);
    let (p, g) = (p.as_ptr(), g.as_mut_ptr());
    let mut acc = Floats::zeros(2 * HIDDEN);
    let mut back = Floats::zeros(2 * HIDDEN);
    let (acc, back) = (acc.as_mut_ptr(), back.as_mut_ptr());
    let (mut own, mut opp) = ([0u16; 32], [0u16; 32]);
    let (zero, one) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
    let mut total = 0f64;
    for r in recs {
        let n = r.features(&mut own, &mut opp);
        let bucket = (n - 2) / 4;
        accumulate(p, &own[..n], acc);
        accumulate(p, &opp[..n], acc.add(HIDDEN));
        let s = sigmoid(output(p, acc, bucket));
        let d = s - target(r);
        total += (d * d) as f64;
        let dout = 2.0 * d * s * (1.0 - s);

        // Output layer, and the slope each hidden value passes down.
        let (vd, v2d) = (_mm256_set1_ps(dout), _mm256_set1_ps(2.0 * dout));
        let w = p.add(OUT + bucket * 2 * HIDDEN);
        let gw = g.add(OUT + bucket * 2 * HIDDEN);
        *g.add(OUT_BIAS + bucket) += dout;
        for i in (0..2 * HIDDEN).step_by(8) {
            let a = _mm256_load_ps(acc.add(i));
            let live = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GT_OQ>(a, zero),
                _mm256_cmp_ps::<_CMP_LT_OQ>(a, one),
            );
            let c = _mm256_min_ps(_mm256_max_ps(a, zero), one);
            let sq = _mm256_mul_ps(c, c);
            _mm256_store_ps(gw.add(i), _mm256_fmadd_ps(sq, vd, _mm256_load_ps(gw.add(i))));
            let slope = _mm256_mul_ps(_mm256_mul_ps(c, v2d), _mm256_load_ps(w.add(i)));
            _mm256_store_ps(back.add(i), _mm256_and_ps(slope, live));
        }
        // Input layer: only the rows that were active.
        for (feats, b) in [(&own[..n], back), (&opp[..n], back.add(HIDDEN))] {
            for i in (0..HIDDEN).step_by(8) {
                let q = g.add(FT_BIAS + i);
                _mm256_store_ps(q, _mm256_add_ps(_mm256_load_ps(q), _mm256_load_ps(b.add(i))));
            }
            for &f in feats {
                let row = g.add(f as usize * HIDDEN);
                for i in (0..HIDDEN).step_by(8) {
                    let q = row.add(i);
                    _mm256_store_ps(q, _mm256_add_ps(_mm256_load_ps(q), _mm256_load_ps(b.add(i))));
                }
            }
        }
    }
    total
}

/// Plain f64 version of the same loss, used only to check `backward`.
pub fn reference_loss(p: &[f64], recs: &[Rec]) -> f64 {
    let mut total = 0.0;
    for r in recs {
        let (mut own, mut opp) = ([0u16; 32], [0u16; 32]);
        let n = r.features(&mut own, &mut opp);
        let bucket = (n - 2) / 4;
        let mut out = p[OUT_BIAS + bucket];
        for (side, feats) in [&own[..n], &opp[..n]].into_iter().enumerate() {
            for h in 0..HIDDEN {
                let a: f64 = p[FT_BIAS + h]
                    + feats.iter().map(|&f| p[f as usize * HIDDEN + h]).sum::<f64>();
                out += a.clamp(0.0, 1.0).powi(2) * p[OUT + (bucket * 2 + side) * HIDDEN + h];
            }
        }
        let share = SCORE_SHARE as f64;
        let t = share / (1.0 + (-(r.score as f64) / SCALE as f64).exp())
            + (1.0 - share) * (r.result as f64 + 1.0) / 2.0;
        total += (1.0 / (1.0 + (-out).exp()) - t).powi(2);
    }
    total
}

/// Net format v1: little-endian i16, no header.
pub fn quantise(p: &[f32]) -> Vec<i16> {
    let q = |x: f32, scale: i32| {
        let v = (x * scale as f32).round();
        assert!(v.abs() <= i16::MAX as f32, "weight does not fit i16");
        v as i16
    };
    p.iter()
        .enumerate()
        .map(|(i, &x)| match i {
            _ if i < OUT => q(x, QA),
            _ if i < OUT_BIAS => q(x, QB),
            _ => q(x, QA * QB),
        })
        .collect()
}

/// Plain rounding shifts scores by several points, because many small errors add up. Here the
/// input weights are rounded plainly. Then, per bucket, each output weight (and the bias) is
/// rounded up or down so that the integer net stays closest to the float net on `recs`.
pub fn quantise_fitted(p: &Floats, recs: &[Rec]) -> Vec<i16> {
    const N: usize = 2 * HIDDEN + 1;
    let mut net = quantise(p);
    // Least squares: gram = sum of x * x', goal = sum of x * float output.
    let mut gram = vec![vec![0f64; N * N]; BUCKETS];
    let mut goal = vec![[0f64; N]; BUCKETS];
    let (mut own, mut opp) = ([0u16; 32], [0u16; 32]);
    for r in recs {
        let n = r.features(&mut own, &mut opp);
        let mut x = [1f64; N];
        for (side, feats) in [&own[..n], &opp[..n]].into_iter().enumerate() {
            for h in 0..HIDDEN {
                let sum = |at: usize| feats.iter().map(|&f| net[f as usize * HIDDEN + at] as i32).sum::<i32>();
                let a = (net[FT_BIAS + h] as i32 + sum(h)).clamp(0, QA) as f64 / QA as f64;
                x[side * HIDDEN + h] = a * a;
            }
        }
        let want = forward(p, r) as f64;
        for (a, v) in goal[(n - 2) / 4].iter_mut().zip(&x) {
            *a += v * want;
        }
        let g = &mut gram[(n - 2) / 4];
        for i in (0..N).filter(|&i| x[i] != 0.0) {
            for (a, b) in g[i * N..(i + 1) * N].iter_mut().zip(&x) {
                *a += x[i] * b;
            }
        }
    }
    let limit = (CLIP * QB as f32).ceil() as i16;
    for (b, g) in gram.iter().enumerate() {
        let at = OUT + b * 2 * HIDDEN;
        // pull = half the slope of the squared error for each weight.
        let now = |j: usize| {
            if j + 1 == N { net[OUT_BIAS + b] as f64 / (QA * QB) as f64 } else { net[at + j] as f64 / QB as f64 }
        };
        let mut pull: Vec<f64> = (0..N)
            .map(|i| (0..N).map(|j| g[i * N + j] * now(j)).sum::<f64>() - goal[b][i])
            .collect();
        for _pass in 0..50 {
            let mut changed = false;
            for i in 0..N {
                let diag = g[i * N + i];
                if diag == 0.0 {
                    continue;
                }
                let (slot, unit) = if i + 1 == N { (OUT_BIAS + b, QA * QB) } else { (at + i, QB) };
                let wanted = (-pull[i] / diag * unit as f64).round();
                let old = net[slot];
                // Weights stay next to their float value. The bias may use its full range.
                let float = p[slot] as f64 * unit as f64;
                let (lo, hi) = if i + 1 == N {
                    (-32767.0, 32767.0)
                } else {
                    (float.floor().max(-limit as f64), float.ceil().min(limit as f64))
                };
                let new = (old as f64 + wanted).clamp(lo, hi) as i16;
                if new != old {
                    let d = (new - old) as f64 / unit as f64;
                    net[slot] = new;
                    for (q, a) in pull.iter_mut().zip(&g[i * N..(i + 1) * N]) {
                        *q += a * d;
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
    net
}

pub fn to_bytes(net: &[i16]) -> Vec<u8> {
    net.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn from_bytes(b: &[u8]) -> Result<Vec<i16>, String> {
    if b.len() != NET_BYTES {
        return Err(format!("net is {} bytes, expected {NET_BYTES}", b.len()));
    }
    Ok(b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect())
}

/// Integer evaluation written straight from the format text, on an ordinary
/// board. It shares no code with the training path on purpose.
pub fn evaluate(net: &[i16], pos: &Position) -> i32 {
    let stm = pos.side_to_move();
    let mut sum = 0i64;
    let mut count = 0;
    for side in 0..2 {
        let me = if side == 0 { stm } else { !stm };
        let king = pos.king_sq(me).index() as usize;
        let mut acc = [0i32; HIDDEN];
        for (h, a) in acc.iter_mut().enumerate() {
            *a = net[FT_BIAS + h] as i32;
        }
        count = 0;
        for sq in 0..64usize {
            let pc = pos.piece_at(Square::new(sq as u32));
            if pc.piece_type() == PieceType::None {
                continue;
            }
            count += 1;
            let mut s = sq;
            if me == Color::Black {
                s ^= 56;
            }
            if king % 8 >= 4 {
                s ^= 7;
            }
            let colour = if pc.color() == me { 0 } else { 1 };
            let input = colour * 384 + pc.piece_type().ordinal() as usize * 64 + s;
            for (h, a) in acc.iter_mut().enumerate() {
                *a += net[input * HIDDEN + h] as i32;
            }
        }
        let bucket = (count - 2) / 4;
        for (h, &a) in acc.iter().enumerate() {
            assert!(i16::try_from(a).is_ok(), "accumulator does not fit i16");
            let c = a.clamp(0, QA) as i64;
            sum += c * c * net[OUT + (bucket * 2 + side) * HIDDEN + h] as i64;
        }
    }
    assert!(i32::try_from(sum).is_ok(), "output sum does not fit i32");
    let bias = net[OUT_BIAS + (count - 2) / 4] as i64;
    ((sum / QA as i64 + bias) * SCALE as i64 / (QA * QB) as i64) as i32
}
