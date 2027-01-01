//! Position state, FEN, and make-move. A move makes a new copy of the board,
//! so there is no unmake.

use crate::attacks as att;
use crate::types::*;
use crate::zobrist::KEYS;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Castling right bits.
const WK: u8 = 1;
const WQ: u8 = 2;
const BK: u8 = 4;
const BQ: u8 = 8;

#[derive(Clone, Copy)]
pub struct Board {
    pub kinds: [u64; 6],
    pub colors: [u64; 2],
    pub mailbox: [u8; 64],
    pub key: u64,
    pub pawn_key: u64,
    pub side_keys: [u64; 2],
    /// Enemy pieces giving check to the side to move.
    pub checkers: u64,
    pub fullmove: u16,
    pub stm: u8,
    pub castling: u8,
    /// Set only when an en passant capture is really legal.
    pub ep: u8,
    pub halfmove: u8,
    /// Plies since the last null move (search only), to bound repetition scans.
    pub since_null: u8,
}

fn castling_mask(sq: usize) -> u8 {
    match sq {
        0 => WQ,
        4 => WK | WQ,
        7 => WK,
        56 => BQ,
        60 => BK | BQ,
        63 => BK,
        _ => 0,
    }
}

impl Board {
    fn empty() -> Board {
        Board {
            kinds: [0; 6],
            colors: [0; 2],
            mailbox: [NO_PIECE as u8; 64],
            key: 0,
            pawn_key: 0,
            side_keys: [0; 2],
            checkers: 0,
            fullmove: 1,
            stm: 0,
            castling: 0,
            ep: NO_SQ,
            halfmove: 0,
            since_null: 0,
        }
    }

    #[inline(always)]
    pub fn us(&self) -> usize {
        self.stm as usize
    }
    #[inline(always)]
    pub fn occ(&self) -> u64 {
        self.colors[0] | self.colors[1]
    }
    #[inline(always)]
    pub fn of(&self, color: usize, kind: usize) -> u64 {
        self.colors[color] & self.kinds[kind]
    }
    #[inline(always)]
    pub fn piece_on(&self, sq: usize) -> usize {
        self.mailbox[sq] as usize
    }
    #[inline(always)]
    pub fn king_sq(&self, color: usize) -> usize {
        self.of(color, KING).trailing_zeros() as usize & 63
    }
    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.checkers != 0
    }
    /// Kind taken by a move. En passant gives a pawn, a quiet move gives 6.
    #[inline(always)]
    pub fn captured_kind(&self, m: Move) -> usize {
        if m.flag() == EN_PASSANT {
            PAWN
        } else if m.is_capture() {
            piece_kind(self.piece_on(m.to()))
        } else {
            6
        }
    }
    /// True when the side has anything besides king and pawns.
    #[inline(always)]
    pub fn has_pieces(&self, color: usize) -> bool {
        self.colors[color] & !(self.kinds[PAWN] | self.kinds[KING]) != 0
    }

    #[inline(always)]
    fn toggle(&mut self, color: usize, kind: usize, sq: usize) {
        let bit = 1u64 << sq;
        self.kinds[kind] ^= bit;
        self.colors[color] ^= bit;
        let k = KEYS.piece[color * 6 + kind][sq];
        self.key ^= k;
        if kind == PAWN {
            self.pawn_key ^= k;
        } else {
            self.side_keys[color] ^= k;
        }
    }
    #[inline(always)]
    fn put(&mut self, color: usize, kind: usize, sq: usize) {
        self.toggle(color, kind, sq);
        self.mailbox[sq] = (color * 6 + kind) as u8;
    }
    #[inline(always)]
    fn take(&mut self, color: usize, kind: usize, sq: usize) {
        self.toggle(color, kind, sq);
        self.mailbox[sq] = NO_PIECE as u8;
    }

    /// All pieces of both colors that attack `sq` with the given occupancy.
    #[inline]
    pub fn attackers_to(&self, sq: usize, occ: u64) -> u64 {
        att::pawn(BLACK, sq) & self.of(WHITE, PAWN)
            | att::pawn(WHITE, sq) & self.of(BLACK, PAWN)
            | att::knight(sq) & self.kinds[KNIGHT]
            | att::king(sq) & self.kinds[KING]
            | att::rook(sq, occ) & (self.kinds[ROOK] | self.kinds[QUEEN])
            | att::bishop(sq, occ) & (self.kinds[BISHOP] | self.kinds[QUEEN])
    }

    #[inline]
    pub fn is_attacked(&self, sq: usize, by: usize, occ: u64) -> bool {
        self.attackers_to(sq, occ) & self.colors[by] != 0
    }

    /// Every square attacked by a side, looking through the other side's king.
    pub fn threats(&self, by: usize) -> u64 {
        let occ = self.occ() ^ self.of(by ^ 1, KING);
        let mut out = att::pawn_set(by, self.of(by, PAWN)) | att::king(self.king_sq(by));
        let mut bb = self.of(by, KNIGHT);
        while bb != 0 {
            out |= att::knight(att::pop(&mut bb));
        }
        bb = self.colors[by] & (self.kinds[BISHOP] | self.kinds[QUEEN]);
        while bb != 0 {
            out |= att::bishop(att::pop(&mut bb), occ);
        }
        bb = self.colors[by] & (self.kinds[ROOK] | self.kinds[QUEEN]);
        while bb != 0 {
            out |= att::rook(att::pop(&mut bb), occ);
        }
        out
    }

    /// Own pieces that shield their king from a slider.
    pub fn pinned(&self, color: usize) -> u64 {
        let king = self.king_sq(color);
        let them = self.colors[color ^ 1];
        let occ = self.occ();
        let mut snipers = (att::rook(king, them) & (self.kinds[ROOK] | self.kinds[QUEEN])
            | att::bishop(king, them) & (self.kinds[BISHOP] | self.kinds[QUEEN]))
            & them;
        let mut pinned = 0;
        while snipers != 0 {
            let blockers = att::between(king, att::pop(&mut snipers)) & occ;
            if blockers & blockers.wrapping_sub(1) == 0 {
                pinned |= blockers;
            }
        }
        pinned & self.colors[color]
    }

    /// Is the en passant capture from `from` onto `ep` legal for `us`?
    fn ep_legal(&self, us: usize, from: usize, ep: usize) -> bool {
        let victim = ep ^ 8;
        let gone = 1u64 << victim;
        let occ = (self.occ() ^ 1 << from ^ gone) | 1 << ep;
        self.attackers_to(self.king_sq(us), occ) & self.colors[us ^ 1] & !gone == 0
    }

    /// Keeps the en passant square only if the side to move can use it.
    fn settle_ep(&mut self, ep: usize) {
        let us = self.us();
        let mut pawns = att::pawn(us ^ 1, ep) & self.of(us, PAWN);
        while pawns != 0 {
            if self.ep_legal(us, att::pop(&mut pawns), ep) {
                self.ep = ep as u8;
                self.key ^= KEYS.ep_file[ep & 7];
                return;
            }
        }
    }

    pub fn ep_capture_legal(&self, from: usize) -> bool {
        self.ep_legal(self.us(), from, self.ep as usize)
    }

    fn refresh_checkers(&mut self) {
        let us = self.us();
        self.checkers = self.attackers_to(self.king_sq(us), self.occ()) & self.colors[us ^ 1];
    }

    pub fn make(&self, m: Move) -> Board {
        let mut b = *self;
        let us = self.us();
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        let kind = piece_kind(self.piece_on(from));
        if b.ep != NO_SQ {
            b.key ^= KEYS.ep_file[(b.ep & 7) as usize];
            b.ep = NO_SQ;
        }
        b.halfmove = b.halfmove.saturating_add(1);
        b.since_null = b.since_null.saturating_add(1);
        b.fullmove += us as u16;
        if flag == EN_PASSANT {
            b.take(us ^ 1, PAWN, to ^ 8);
            b.halfmove = 0;
        } else if m.is_capture() {
            b.take(us ^ 1, piece_kind(self.piece_on(to)), to);
            b.halfmove = 0;
        }
        b.take(us, kind, from);
        b.put(us, if m.is_promotion() { m.promo_kind() } else { kind }, to);
        if kind == PAWN {
            b.halfmove = 0;
        }
        if m.is_castle() {
            let (rf, rt) = if flag == CASTLE_K { (to + 1, to - 1) } else { (to - 2, to + 1) };
            b.take(us, ROOK, rf);
            b.put(us, ROOK, rt);
        }
        let rights = b.castling & !(castling_mask(from) | castling_mask(to));
        if rights != b.castling {
            b.key ^= KEYS.castling[b.castling as usize] ^ KEYS.castling[rights as usize];
            b.castling = rights;
        }
        b.stm ^= 1;
        b.key ^= KEYS.side;
        if flag == DOUBLE_PUSH {
            b.settle_ep(to ^ 8);
        }
        b.refresh_checkers();
        b
    }

    pub fn make_null(&self) -> Board {
        let mut b = *self;
        if b.ep != NO_SQ {
            b.key ^= KEYS.ep_file[(b.ep & 7) as usize];
            b.ep = NO_SQ;
        }
        b.stm ^= 1;
        b.key ^= KEYS.side;
        b.halfmove = b.halfmove.saturating_add(1);
        b.since_null = 0;
        b.checkers = 0;
        b
    }

    /// Neither side can ever mate: bare kings, or one single minor piece.
    pub fn insufficient_material(&self) -> bool {
        let occ = self.occ();
        occ.count_ones() <= 3
            && (self.kinds[PAWN] | self.kinds[ROOK] | self.kinds[QUEEN]) == 0
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let mut parts = fen.split_whitespace();
        let mut b = Board::empty();
        let placement = parts.next().ok_or("empty FEN")?;
        let rows: Vec<&str> = placement.split('/').collect();
        if rows.len() != 8 {
            return Err("FEN needs 8 ranks".into());
        }
        for (i, row) in rows.iter().enumerate() {
            let mut file = 0;
            for c in row.chars() {
                if let Some(d) = c.to_digit(10) {
                    file += d as usize;
                    continue;
                }
                let kind = "pnbrqk".find(c.to_ascii_lowercase()).ok_or("bad piece in FEN")?;
                if file > 7 {
                    return Err("FEN rank too long".into());
                }
                b.put(c.is_ascii_lowercase() as usize, kind, (7 - i) * 8 + file);
                file += 1;
            }
            if file != 8 {
                return Err("FEN rank has wrong length".into());
            }
        }
        for color in 0..2 {
            if b.of(color, KING).count_ones() != 1 {
                return Err("each side needs exactly one king".into());
            }
        }
        if b.kinds[PAWN] & (att::RANK_1 | att::RANK_1 << 56) != 0 {
            return Err("pawn on first or last rank".into());
        }
        if b.occ().count_ones() > 32 {
            return Err("more than 32 pieces".into());
        }
        if parts.next() == Some("b") {
            b.stm = 1;
            b.key ^= KEYS.side;
        }
        for c in parts.next().unwrap_or("-").chars() {
            let (bit, king, rook, color) = match c {
                'K' => (WK, 4, 7, 0),
                'Q' => (WQ, 4, 0, 0),
                'k' => (BK, 60, 63, 1),
                'q' => (BQ, 60, 56, 1),
                _ => continue,
            };
            // Ignore rights that the piece placement contradicts.
            if b.piece_on(king) == color * 6 + KING && b.piece_on(rook) == color * 6 + ROOK {
                b.castling |= bit;
            }
        }
        b.key ^= KEYS.castling[b.castling as usize];
        let ep = parts.next().unwrap_or("-").as_bytes();
        let us = b.us();
        if b.is_attacked(b.king_sq(us ^ 1), us, b.occ()) {
            return Err("side not to move is in check".into());
        }
        if ep.len() == 2 && (b'a'..=b'h').contains(&ep[0]) && ep[1] == [b'6', b'3'][us] {
            let sq = (ep[0] - b'a') as usize + [40, 16][us];
            if b.piece_on(sq ^ 8) == (us ^ 1) * 6 + PAWN && b.piece_on(sq) == NO_PIECE {
                b.settle_ep(sq);
            }
        }
        b.halfmove = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0).min(250) as u8;
        b.since_null = b.halfmove;
        b.fullmove = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(1).clamp(1, 9999) as u16;
        b.refresh_checkers();
        Ok(b)
    }

    pub fn fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut gap = 0;
            for f in 0..8 {
                let p = self.piece_on(r * 8 + f);
                if p == NO_PIECE {
                    gap += 1;
                    continue;
                }
                if gap > 0 {
                    s += &gap.to_string();
                    gap = 0;
                }
                s.push(b"PNBRQKpnbrqk"[p] as char);
            }
            if gap > 0 {
                s += &gap.to_string();
            }
            if r > 0 {
                s.push('/');
            }
        }
        s += if self.stm == 0 { " w " } else { " b " };
        if self.castling == 0 {
            s.push('-');
        }
        for (bit, c) in [(WK, 'K'), (WQ, 'Q'), (BK, 'k'), (BQ, 'q')] {
            if self.castling & bit != 0 {
                s.push(c);
            }
        }
        let ep = if self.ep == NO_SQ { "-".to_string() } else { sq_name(self.ep as usize) };
        format!("{s} {ep} {} {}", self.halfmove, self.fullmove)
    }

    pub fn can_castle(&self, color: usize, king_side: bool) -> bool {
        let bit = if king_side { WK } else { WQ } << (2 * color);
        self.castling & bit != 0
    }

    /// All hash keys rebuilt from the placement, for the self test.
    pub fn keys_from_scratch(&self) -> (u64, u64, [u64; 2]) {
        let mut b = Board::empty();
        for sq in 0..64 {
            let p = self.piece_on(sq);
            if p != NO_PIECE {
                b.put(piece_color(p), piece_kind(p), sq);
            }
        }
        b.key ^= KEYS.castling[self.castling as usize];
        if self.stm == 1 {
            b.key ^= KEYS.side;
        }
        if self.ep != NO_SQ {
            b.key ^= KEYS.ep_file[(self.ep & 7) as usize];
        }
        (b.key, b.pawn_key, b.side_keys)
    }
}
