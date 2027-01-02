//! Hash keys, built at compile time from a fixed seed.

use crate::rng::Rng;

pub struct Keys {
    pub piece: [[u64; 64]; 12],
    pub castling: [u64; 16],
    pub ep_file: [u64; 8],
    pub side: u64,
}

const fn build() -> Keys {
    let mut keys = Keys { piece: [[0; 64]; 12], castling: [0; 16], ep_file: [0; 8], side: 0 };
    let mut state = 0x5649_4A4F_4F50_0001u64;
    let mut p = 0;
    while p < 12 {
        let mut s = 0;
        while s < 64 {
            let (n, v) = Rng::step(state);
            state = n;
            keys.piece[p][s] = v;
            s += 1;
        }
        p += 1;
    }
    let mut i = 1;
    while i < 16 {
        let (n, v) = Rng::step(state);
        state = n;
        keys.castling[i] = v;
        i += 1;
    }
    i = 0;
    while i < 8 {
        let (n, v) = Rng::step(state);
        state = n;
        keys.ep_file[i] = v;
        i += 1;
    }
    keys.side = Rng::step(state).1;
    keys
}

pub static KEYS: Keys = build();
