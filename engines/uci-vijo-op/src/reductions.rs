//! Base late-move reductions, in 1/1024 plies.

use crate::knobs as k;

/// ln(depth) * ln(move count), in 1/1024.
pub struct Reductions([[i32; 64]; 64]);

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
        let mut t = [[0; 64]; 64];
        for (d, row) in t.iter_mut().enumerate().skip(1) {
            for (c, cell) in row.iter_mut().enumerate().skip(1) {
                *cell = (1024.0 * ln(d as f64) * ln(c as f64)) as i32;
            }
        }
        Reductions(t)
    }

    #[inline(always)]
    pub fn get(&self, noisy: bool, depth: i32, count: i32) -> i32 {
        let product = self.0[depth.min(63) as usize][count.min(63) as usize];
        if noisy {
            k::late_capture() + product * k::late_capture_slope() / 1024
        } else {
            k::late_quiet() + product * k::late_quiet_slope() / 1024
        }
    }
}
