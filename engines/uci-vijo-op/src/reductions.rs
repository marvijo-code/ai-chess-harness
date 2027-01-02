//! Base late-move reductions, in 1/1024 plies.

pub struct Reductions([[[i32; 64]; 64]; 2]);

/// Natural logarithm from basic arithmetic only. System math libraries differ
/// in the last digit, and the search must be the same on every machine.
fn ln(x: f64) -> f64 {
    let (mut m, mut twos) = (x, 0.0);
    while m > 1.5 {
        m /= 2.0;
        twos += 1.0;
    }
    let y = (m - 1.0) / (m + 1.0);
    let (mut term, mut sum) = (y, 0.0);
    for k in 0..20 {
        sum += term / (2 * k + 1) as f64;
        term *= y * y;
    }
    2.0 * sum + twos * 0.693_147_180_559_945_3
}

impl Reductions {
    pub fn new() -> Reductions {
        let mut t = [[[0; 64]; 64]; 2];
        for d in 1..64 {
            for c in 1..64 {
                let product = ln(d as f64) * ln(c as f64);
                t[0][d][c] = (1024.0 * (0.75 + product / 2.3)) as i32;
                t[1][d][c] = (1024.0 * (0.1 + product / 3.4)) as i32;
            }
        }
        Reductions(t)
    }

    #[inline(always)]
    pub fn get(&self, noisy: bool, depth: i32, count: i32) -> i32 {
        self.0[noisy as usize][depth.min(63) as usize][count.min(63) as usize]
    }
}
