//! Small shared types: squares, pieces, moves, scores.

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
pub const NO_PIECE: usize = 12;

pub const NO_SQ: u8 = 64;

pub const MAX_PLY: usize = 200;
pub const INF: i32 = 32001;
pub const MATE: i32 = 32000;
pub const NO_SCORE: i32 = 32002;
/// Scores above this are "mate in N".
pub const MATE_BOUND: i32 = MATE - 2 * MAX_PLY as i32;

pub fn is_mate(score: i32) -> bool {
    score.abs() >= MATE_BOUND
}

/// Piece code in the mailbox: color * 6 + kind, or NO_PIECE.
#[inline(always)]
pub fn piece_kind(piece: usize) -> usize {
    if piece >= 6 { piece - 6 } else { piece }
}

#[inline(always)]
pub fn piece_color(piece: usize) -> usize {
    (piece >= 6) as usize
}

pub fn sq_name(sq: usize) -> String {
    let file = (b'a' + (sq & 7) as u8) as char;
    let rank = (b'1' + (sq >> 3) as u8) as char;
    format!("{file}{rank}")
}

pub const QUIET: u16 = 0;
pub const DOUBLE_PUSH: u16 = 1;
pub const CASTLE_K: u16 = 2;
pub const CASTLE_Q: u16 = 3;
pub const CAPTURE: u16 = 4;
pub const EN_PASSANT: u16 = 5;
pub const PROMO: u16 = 8;

/// from (6 bits) | to (6 bits) | flag (4 bits).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);

    #[inline(always)]
    pub fn new(from: usize, to: usize, flag: u16) -> Move {
        Move(from as u16 | (to as u16) << 6 | flag << 12)
    }
    #[inline(always)]
    pub fn from(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline(always)]
    pub fn to(self) -> usize {
        (self.0 >> 6 & 63) as usize
    }
    #[inline(always)]
    pub fn flag(self) -> u16 {
        self.0 >> 12
    }
    #[inline(always)]
    pub fn from_to(self) -> usize {
        (self.0 & 4095) as usize
    }
    #[inline(always)]
    pub fn is_capture(self) -> bool {
        self.flag() & 4 != 0
    }
    #[inline(always)]
    pub fn is_promotion(self) -> bool {
        self.flag() & 8 != 0
    }
    /// Captures and promotions change material; everything else is quiet.
    #[inline(always)]
    pub fn is_noisy(self) -> bool {
        self.flag() & 12 != 0
    }
    #[inline(always)]
    pub fn is_castle(self) -> bool {
        self.flag() == CASTLE_K || self.flag() == CASTLE_Q
    }
    #[inline(always)]
    pub fn promo_kind(self) -> usize {
        (self.flag() & 3) as usize + KNIGHT
    }
    pub fn uci(self) -> String {
        if self == Move::NONE {
            return "0000".to_string();
        }
        let mut s = sq_name(self.from()) + &sq_name(self.to());
        if self.is_promotion() {
            s.push(['n', 'b', 'r', 'q'][self.promo_kind() - KNIGHT]);
        }
        s
    }
}

pub struct MoveList {
    moves: [Move; 256],
    len: usize,
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> MoveList {
        MoveList { moves: [Move::NONE; 256], len: 0 }
    }
    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        self.moves[self.len] = m;
        self.len += 1;
    }
    #[inline(always)]
    pub fn swap(&mut self, a: usize, b: usize) {
        self.moves.swap(a, b);
    }
    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}
