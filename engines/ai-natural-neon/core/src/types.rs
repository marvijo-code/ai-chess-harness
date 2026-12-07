#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[inline(always)]
    pub fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }

    #[inline(always)]
    pub fn idx(self) -> usize {
        self as usize
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PieceType {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl PieceType {
    #[inline(always)]
    pub fn idx(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub fn from_idx(i: usize) -> PieceType {
        match i {
            0 => PieceType::Pawn,
            1 => PieceType::Knight,
            2 => PieceType::Bishop,
            3 => PieceType::Rook,
            4 => PieceType::Queen,
            _ => PieceType::King,
        }
    }

    pub fn promo_char(self) -> char {
        match self {
            PieceType::Knight => 'n',
            PieceType::Bishop => 'b',
            PieceType::Rook => 'r',
            PieceType::Queen => 'q',
            _ => ' ',
        }
    }
}

pub const MATE_SCORE: i32 = 100_000;
pub const MATE_BOUND: i32 = MATE_SCORE - 512;
pub const INF: i32 = 200_000;
pub const MAX_PLY: usize = 96;

pub const CASTLE_WK: u8 = 1;
pub const CASTLE_WQ: u8 = 2;
pub const CASTLE_BK: u8 = 4;
pub const CASTLE_BQ: u8 = 8;

pub const FLAG_NORMAL: u32 = 0;
pub const FLAG_DOUBLE_PUSH: u32 = 1;
pub const FLAG_EP: u32 = 2;
pub const FLAG_CASTLE: u32 = 3;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct Move(pub u32);

impl Move {
    pub const NONE: Move = Move(0);

    #[inline(always)]
    pub fn new(from: u8, to: u8, promo: u8, flag: u32) -> Move {
        Move(
            (from as u32)
                | ((to as u32) << 6)
                | ((promo as u32) << 12)
                | (flag << 15),
        )
    }

    #[inline(always)]
    pub fn is_none(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub fn from_sq(self) -> u8 {
        (self.0 & 63) as u8
    }

    #[inline(always)]
    pub fn to_sq(self) -> u8 {
        ((self.0 >> 6) & 63) as u8
    }

    /// 0 = no promo, else PieceType idx (1=N, 2=B, 3=R, 4=Q)
    #[inline(always)]
    pub fn promo_raw(self) -> u8 {
        ((self.0 >> 12) & 7) as u8
    }

    #[inline(always)]
    pub fn promo_piece(self) -> Option<PieceType> {
        let p = self.promo_raw();
        if p == 0 {
            None
        } else {
            Some(PieceType::from_idx(p as usize))
        }
    }

    #[inline(always)]
    pub fn flag(self) -> u32 {
        (self.0 >> 15) & 3
    }

    #[inline(always)]
    pub fn is_ep(self) -> bool {
        self.flag() == FLAG_EP
    }

    #[inline(always)]
    pub fn is_castle(self) -> bool {
        self.flag() == FLAG_CASTLE
    }

    #[inline(always)]
    pub fn is_double_push(self) -> bool {
        self.flag() == FLAG_DOUBLE_PUSH
    }

    pub fn to_uci(self) -> String {
        if self.is_none() {
            return "0000".to_string();
        }
        let f = self.from_sq();
        let t = self.to_sq();
        let mut s = String::with_capacity(5);
        s.push((b'a' + (f & 7)) as char);
        s.push((b'1' + (f >> 3)) as char);
        s.push((b'a' + (t & 7)) as char);
        s.push((b'1' + (t >> 3)) as char);
        if let Some(p) = self.promo_piece() {
            s.push(p.promo_char());
        }
        s
    }
}

#[inline(always)]
pub fn sq_file(sq: u8) -> u8 {
    sq & 7
}

#[inline(always)]
pub fn sq_rank(sq: u8) -> u8 {
    sq >> 3
}

#[inline(always)]
pub fn make_sq(file: u8, rank: u8) -> u8 {
    (rank << 3) | file
}

pub fn parse_square(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() != 2 {
        return None;
    }
    let f = b[0].wrapping_sub(b'a');
    let r = b[1].wrapping_sub(b'1');
    if f < 8 && r < 8 {
        Some(make_sq(f, r))
    } else {
        None
    }
}
