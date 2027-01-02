//! Tiny deterministic generator (splitmix64) for hash keys and self tests.

pub struct Rng(pub u64);

impl Rng {
    pub const fn step(state: u64) -> (u64, u64) {
        let s = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (s, z ^ (z >> 31))
    }
    pub fn next(&mut self) -> u64 {
        let (s, v) = Rng::step(self.0);
        self.0 = s;
        v
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}
