use std::sync::OnceLock;

pub struct ZobristKeys {
    pub piece: [[[u64; 64]; 6]; 2],
    pub side: u64,
    pub castling: [u64; 16],
    pub ep_file: [u64; 8],
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

static KEYS: OnceLock<ZobristKeys> = OnceLock::new();

pub fn keys() -> &'static ZobristKeys {
    KEYS.get_or_init(|| {
        let mut rng = 0x2026_1207_4E45_4F4E_u64;
        let mut piece = [[[0u64; 64]; 6]; 2];
        for c in 0..2 {
            for p in 0..6 {
                for s in 0..64 {
                    piece[c][p][s] = splitmix64(&mut rng);
                }
            }
        }
        let side = splitmix64(&mut rng);
        let mut castling = [0u64; 16];
        for item in &mut castling {
            *item = splitmix64(&mut rng);
        }
        let mut ep_file = [0u64; 8];
        for item in &mut ep_file {
            *item = splitmix64(&mut rng);
        }
        ZobristKeys {
            piece,
            side,
            castling,
            ep_file,
        }
    })
}
