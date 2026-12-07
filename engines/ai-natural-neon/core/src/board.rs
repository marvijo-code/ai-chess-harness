use crate::bitboard::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, pop_lsb, rook_attacks, tables,
};
use crate::types::{
    make_sq, parse_square, sq_file, sq_rank, Color, Move, PieceType, CASTLE_BK, CASTLE_BQ,
    CASTLE_WK, CASTLE_WQ,
};
use crate::zobrist;

#[derive(Copy, Clone, Debug)]
pub struct UndoEntry {
    pub hash: u64,
    pub halfmove: u16,
    pub castling: u8,
    pub ep_square: Option<u8>,
    pub captured: Option<PieceType>,
    pub mv: Move,
}

#[derive(Clone)]
pub struct Board {
    pub pieces: [[u64; 6]; 2],
    pub occ: [u64; 2],
    pub all_occ: u64,
    pub mailbox: [Option<(Color, PieceType)>; 64],
    pub side: Color,
    pub castling: u8,
    pub ep_square: Option<u8>,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
    pub history: Vec<UndoEntry>,
}

const CASTLING_RIGHTS_MASK: [u8; 64] = {
    let mut m = [15u8; 64];
    m[0] = !CASTLE_WQ & 15; // a1
    m[4] = !(CASTLE_WK | CASTLE_WQ) & 15; // e1
    m[7] = !CASTLE_WK & 15; // h1
    m[56] = !CASTLE_BQ & 15; // a8
    m[60] = !(CASTLE_BK | CASTLE_BQ) & 15; // e8
    m[63] = !CASTLE_BK & 15; // h8
    m
};

impl Board {
    pub fn new_empty() -> Self {
        Self {
            pieces: [[0; 6]; 2],
            occ: [0; 2],
            all_occ: 0,
            mailbox: [None; 64],
            side: Color::White,
            castling: 0,
            ep_square: None,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            pawn_hash: 0,
            history: Vec::with_capacity(256),
        }
    }

    pub fn startpos() -> Self {
        Self::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
            .expect("valid startpos FEN")
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err("FEN must have at least 4 fields".into());
        }
        let mut board = Self::new_empty();
        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err("FEN board must have 8 ranks".into());
        }
        for (ri, rank_str) in ranks.iter().enumerate() {
            let rank = 7 - ri as u8;
            let mut file = 0u8;
            for ch in rank_str.chars() {
                if let Some(d) = ch.to_digit(10) {
                    file += d as u8;
                } else {
                    if file >= 8 {
                        return Err("FEN rank overflow".into());
                    }
                    let (color, pt) = match ch {
                        'P' => (Color::White, PieceType::Pawn),
                        'N' => (Color::White, PieceType::Knight),
                        'B' => (Color::White, PieceType::Bishop),
                        'R' => (Color::White, PieceType::Rook),
                        'Q' => (Color::White, PieceType::Queen),
                        'K' => (Color::White, PieceType::King),
                        'p' => (Color::Black, PieceType::Pawn),
                        'n' => (Color::Black, PieceType::Knight),
                        'b' => (Color::Black, PieceType::Bishop),
                        'r' => (Color::Black, PieceType::Rook),
                        'q' => (Color::Black, PieceType::Queen),
                        'k' => (Color::Black, PieceType::King),
                        _ => return Err(format!("Unexpected FEN char: {ch}")),
                    };
                    board.put_piece(color, pt, make_sq(file, rank));
                    file += 1;
                }
            }
            if file != 8 {
                return Err("FEN rank width != 8".into());
            }
        }
        board.side = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err("Invalid side to move".into()),
        };
        if parts[2] != "-" {
            for ch in parts[2].chars() {
                match ch {
                    'K' => board.castling |= CASTLE_WK,
                    'Q' => board.castling |= CASTLE_WQ,
                    'k' => board.castling |= CASTLE_BK,
                    'q' => board.castling |= CASTLE_BQ,
                    _ => return Err("Invalid castling char".into()),
                }
            }
        }
        if parts[3] != "-" {
            board.ep_square =
                Some(parse_square(parts[3]).ok_or_else(|| "Invalid EP square".to_string())?);
        }
        if parts.len() >= 5 {
            board.halfmove = parts[4].parse().unwrap_or(0);
        }
        if parts.len() >= 6 {
            board.fullmove = parts[5].parse().unwrap_or(1).max(1);
        }
        board.hash = board.compute_hash();
        board.pawn_hash = board.compute_pawn_hash();
        Ok(board)
    }

    #[inline(always)]
    pub fn put_piece(&mut self, c: Color, pt: PieceType, sq: u8) {
        let bit = 1u64 << sq;
        self.pieces[c.idx()][pt.idx()] |= bit;
        self.occ[c.idx()] |= bit;
        self.all_occ |= bit;
        self.mailbox[sq as usize] = Some((c, pt));
        if pt == PieceType::Pawn {
            self.pawn_hash ^= zobrist::keys().piece[c.idx()][0][sq as usize];
        }
    }

    #[inline(always)]
    pub fn remove_piece(&mut self, c: Color, pt: PieceType, sq: u8) {
        let bit = !(1u64 << sq);
        self.pieces[c.idx()][pt.idx()] &= bit;
        self.occ[c.idx()] &= bit;
        self.all_occ &= bit;
        self.mailbox[sq as usize] = None;
        if pt == PieceType::Pawn {
            self.pawn_hash ^= zobrist::keys().piece[c.idx()][0][sq as usize];
        }
    }

    pub fn compute_pawn_hash(&self) -> u64 {
        let k = zobrist::keys();
        let mut h = 0u64;
        for c in 0..2 {
            let mut bb = self.pieces[c][0];
            while bb != 0 {
                let sq = pop_lsb(&mut bb) as usize;
                h ^= k.piece[c][0][sq];
            }
        }
        h
    }

    pub fn compute_hash(&self) -> u64 {
        let k = zobrist::keys();
        let mut h = 0u64;
        for c in 0..2 {
            for p in 0..6 {
                let mut bb = self.pieces[c][p];
                while bb != 0 {
                    let sq = pop_lsb(&mut bb) as usize;
                    h ^= k.piece[c][p][sq];
                }
            }
        }
        if self.side == Color::Black {
            h ^= k.side;
        }
        h ^= k.castling[(self.castling & 15) as usize];
        if let Some(ep) = self.ep_square {
            h ^= k.ep_file[sq_file(ep) as usize];
        }
        h
    }

    #[inline(always)]
    pub fn king_sq(&self, c: Color) -> u8 {
        self.pieces[c.idx()][PieceType::King.idx()].trailing_zeros() as u8
    }

    #[inline(always)]
    pub fn is_square_attacked(&self, sq: u8, by: Color) -> bool {
        self.is_square_attacked_occ(sq, by, self.all_occ)
    }

    #[inline(always)]
    pub fn is_square_attacked_occ(&self, sq: u8, by: Color, occ: u64) -> bool {
        let ci = by.idx();
        let opp = by.flip();
        if (pawn_attacks(opp, sq) & self.pieces[ci][PieceType::Pawn.idx()]) != 0 {
            return true;
        }
        if (knight_attacks(sq) & self.pieces[ci][PieceType::Knight.idx()]) != 0 {
            return true;
        }
        if (king_attacks(sq) & self.pieces[ci][PieceType::King.idx()]) != 0 {
            return true;
        }
        let bq = self.pieces[ci][PieceType::Bishop.idx()] | self.pieces[ci][PieceType::Queen.idx()];
        if bq != 0 && (bishop_attacks(sq, occ) & bq) != 0 {
            return true;
        }
        let rq = self.pieces[ci][PieceType::Rook.idx()] | self.pieces[ci][PieceType::Queen.idx()];
        if rq != 0 && (rook_attacks(sq, occ) & rq) != 0 {
            return true;
        }
        false
    }

    #[inline(always)]
    pub fn attackers_to(&self, sq: u8, occ: u64) -> u64 {
        let mut att = 0u64;
        att |= pawn_attacks(Color::Black, sq) & self.pieces[0][PieceType::Pawn.idx()];
        att |= pawn_attacks(Color::White, sq) & self.pieces[1][PieceType::Pawn.idx()];
        att |= knight_attacks(sq)
            & (self.pieces[0][PieceType::Knight.idx()] | self.pieces[1][PieceType::Knight.idx()]);
        att |= king_attacks(sq)
            & (self.pieces[0][PieceType::King.idx()] | self.pieces[1][PieceType::King.idx()]);
        let bq = self.pieces[0][PieceType::Bishop.idx()]
            | self.pieces[1][PieceType::Bishop.idx()]
            | self.pieces[0][PieceType::Queen.idx()]
            | self.pieces[1][PieceType::Queen.idx()];
        att |= bishop_attacks(sq, occ) & bq;
        let rq = self.pieces[0][PieceType::Rook.idx()]
            | self.pieces[1][PieceType::Rook.idx()]
            | self.pieces[0][PieceType::Queen.idx()]
            | self.pieces[1][PieceType::Queen.idx()];
        att |= rook_attacks(sq, occ) & rq;
        att
    }

    #[inline(always)]
    pub fn in_check(&self) -> bool {
        let kbb = self.pieces[self.side.idx()][PieceType::King.idx()];
        if kbb == 0 {
            return false;
        }
        self.is_square_attacked(kbb.trailing_zeros() as u8, self.side.flip())
    }

    pub fn checkers_and_pins(&self, us: Color) -> (u64, u64) {
        let them = us.flip();
        let ksq = self.king_sq(us);
        let ci = them.idx();
        let checkers = (pawn_attacks(us, ksq) & self.pieces[ci][PieceType::Pawn.idx()])
            | (knight_attacks(ksq) & self.pieces[ci][PieceType::Knight.idx()])
            | (bishop_attacks(ksq, self.all_occ)
                & (self.pieces[ci][PieceType::Bishop.idx()]
                    | self.pieces[ci][PieceType::Queen.idx()]))
            | (rook_attacks(ksq, self.all_occ)
                & (self.pieces[ci][PieceType::Rook.idx()]
                    | self.pieces[ci][PieceType::Queen.idx()]));

        let mut pinned = 0u64;
        let t = tables();
        let snipers = (rook_attacks(ksq, 0)
            & (self.pieces[ci][PieceType::Rook.idx()] | self.pieces[ci][PieceType::Queen.idx()]))
            | (bishop_attacks(ksq, 0)
                & (self.pieces[ci][PieceType::Bishop.idx()]
                    | self.pieces[ci][PieceType::Queen.idx()]));
        let mut s = snipers;
        while s != 0 {
            let sniper_sq = pop_lsb(&mut s);
            let between = t.between[ksq as usize][sniper_sq as usize] & self.all_occ;
            if between.count_ones() == 1 {
                pinned |= between & self.occ[us.idx()];
            }
        }
        (checkers, pinned)
    }

    pub fn make_move(&mut self, mv: Move) {
        let k = zobrist::keys();
        let us = self.side;
        let them = us.flip();
        let from = mv.from_sq();
        let to = mv.to_sq();

        let (_, moving_pt) = self.mailbox[from as usize].expect("piece on from square");
        let mut captured = self.mailbox[to as usize].map(|(_, pt)| pt);

        self.history.push(UndoEntry {
            hash: self.hash,
            halfmove: self.halfmove,
            castling: self.castling,
            ep_square: self.ep_square,
            captured,
            mv,
        });

        let mut h = self.hash;
        if let Some(ep) = self.ep_square {
            h ^= k.ep_file[sq_file(ep) as usize];
        }
        h ^= k.castling[(self.castling & 15) as usize];

        self.ep_square = None;
        self.halfmove += 1;
        if moving_pt == PieceType::Pawn || captured.is_some() || mv.is_ep() {
            self.halfmove = 0;
        }

        // Remove moving piece
        self.remove_piece(us, moving_pt, from);
        h ^= k.piece[us.idx()][moving_pt.idx()][from as usize];

        if mv.is_ep() {
            let cap_sq = match us {
                Color::White => to - 8,
                Color::Black => to + 8,
            };
            self.remove_piece(them, PieceType::Pawn, cap_sq);
            h ^= k.piece[them.idx()][PieceType::Pawn.idx()][cap_sq as usize];
            captured = Some(PieceType::Pawn);
        } else if let Some(cap_pt) = captured {
            self.remove_piece(them, cap_pt, to);
            h ^= k.piece[them.idx()][cap_pt.idx()][to as usize];
        }

        let placed_pt = mv.promo_piece().unwrap_or(moving_pt);
        self.put_piece(us, placed_pt, to);
        h ^= k.piece[us.idx()][placed_pt.idx()][to as usize];

        if mv.is_castle() {
            let (r_from, r_to) = match to {
                6 => (7u8, 5u8),
                2 => (0u8, 3u8),
                62 => (63u8, 61u8),
                58 => (56u8, 59u8),
                _ => unreachable!("invalid castle target"),
            };
            self.remove_piece(us, PieceType::Rook, r_from);
            self.put_piece(us, PieceType::Rook, r_to);
            h ^= k.piece[us.idx()][PieceType::Rook.idx()][r_from as usize];
            h ^= k.piece[us.idx()][PieceType::Rook.idx()][r_to as usize];
        }

        if mv.is_double_push() {
            let ep = match us {
                Color::White => from + 8,
                Color::Black => from - 8,
            };
            self.ep_square = Some(ep);
            h ^= k.ep_file[sq_file(ep) as usize];
        }

        self.castling &= CASTLING_RIGHTS_MASK[from as usize] & CASTLING_RIGHTS_MASK[to as usize];
        h ^= k.castling[(self.castling & 15) as usize];

        if us == Color::Black {
            self.fullmove += 1;
        }
        self.side = them;
        h ^= k.side;
        self.hash = h;

        let _ = captured;
        debug_assert_eq!(self.hash, self.compute_hash());
        debug_assert_eq!(self.pawn_hash, self.compute_pawn_hash());
    }

    pub fn unmake_move(&mut self) {
        let undo = self.history.pop().expect("undo history empty");
        let mv = undo.mv;
        let them = self.side;
        let us = them.flip();
        let from = mv.from_sq();
        let to = mv.to_sq();

        if us == Color::Black {
            self.fullmove -= 1;
        }
        self.side = us;
        self.halfmove = undo.halfmove;
        self.castling = undo.castling;
        self.ep_square = undo.ep_square;
        self.hash = undo.hash;

        let (_, placed_pt) = self.mailbox[to as usize].expect("piece on to square");
        let moving_pt = if mv.promo_raw() != 0 {
            PieceType::Pawn
        } else {
            placed_pt
        };

        self.remove_piece(us, placed_pt, to);
        self.put_piece(us, moving_pt, from);

        if mv.is_ep() {
            let cap_sq = match us {
                Color::White => to - 8,
                Color::Black => to + 8,
            };
            self.put_piece(them, PieceType::Pawn, cap_sq);
        } else if let Some(cap_pt) = undo.captured {
            self.put_piece(them, cap_pt, to);
        }

        if mv.is_castle() {
            let (r_from, r_to) = match to {
                6 => (7u8, 5u8),
                2 => (0u8, 3u8),
                62 => (63u8, 61u8),
                58 => (56u8, 59u8),
                _ => unreachable!("invalid castle target"),
            };
            self.remove_piece(us, PieceType::Rook, r_to);
            self.put_piece(us, PieceType::Rook, r_from);
        }
    }

    pub fn make_null_move(&mut self) -> Option<u8> {
        let k = zobrist::keys();
        let prev_ep = self.ep_square;
        if let Some(ep) = prev_ep {
            self.hash ^= k.ep_file[sq_file(ep) as usize];
        }
        self.ep_square = None;
        self.side = self.side.flip();
        self.hash ^= k.side;
        self.history.push(UndoEntry {
            hash: self.hash,
            halfmove: self.halfmove,
            castling: self.castling,
            ep_square: prev_ep,
            captured: None,
            mv: Move::NONE,
        });
        prev_ep
    }

    pub fn unmake_null_move(&mut self) {
        let undo = self.history.pop().expect("null undo");
        let k = zobrist::keys();
        self.side = self.side.flip();
        self.hash ^= k.side;
        self.ep_square = undo.ep_square;
        if let Some(ep) = self.ep_square {
            self.hash ^= k.ep_file[sq_file(ep) as usize];
        }
    }

    pub fn is_repetition(&self, root_len: usize) -> bool {
        if self.halfmove < 4 || self.history.len() < 4 {
            return false;
        }
        let max_back = (self.halfmove as usize).min(self.history.len());
        let start = self.history.len();
        let stop = start.saturating_sub(max_back);
        let mut count = 0u8;
        let mut idx = start as isize - 2;
        while idx >= stop as isize {
            let i = idx as usize;
            if self.history[i].mv.is_none() {
                // Stop across null moves in search tree
                break;
            }
            if self.history[i].hash == self.hash {
                if i >= root_len {
                    return true; // 2-fold inside search tree
                }
                count += 1;
                if count >= 2 {
                    return true; // 3-fold including game history
                }
            }
            idx -= 2;
        }
        false
    }

    pub fn is_insufficient_material(&self) -> bool {
        let pawns = self.pieces[0][0] | self.pieces[1][0];
        let rooks = self.pieces[0][3] | self.pieces[1][3];
        let queens = self.pieces[0][4] | self.pieces[1][4];
        if (pawns | rooks | queens) != 0 {
            return false;
        }
        let wn = self.pieces[0][1].count_ones();
        let wb = self.pieces[0][2].count_ones();
        let bn = self.pieces[1][1].count_ones();
        let bb = self.pieces[1][2].count_ones();
        let total_minors = wn + wb + bn + bb;
        if total_minors <= 1 {
            return true;
        }
        if total_minors == 2 && wn == 0 && bn == 0 && wb == 1 && bb == 1 {
            const DARK_SQUARES: u64 = 0xAA55_AA55_AA55_AA55;
            let w_dark = (self.pieces[0][2] & DARK_SQUARES) != 0;
            let b_dark = (self.pieces[1][2] & DARK_SQUARES) != 0;
            return w_dark == b_dark;
        }
        false
    }

    pub fn has_non_pawn_material(&self, c: Color) -> bool {
        let ci = c.idx();
        (self.pieces[ci][1] | self.pieces[ci][2] | self.pieces[ci][3] | self.pieces[ci][4]) != 0
    }

    /// Fast check test for a legal move without mutating board state.
    pub fn gives_check(&self, mv: Move) -> bool {
        let us = self.side;
        let them = us.flip();
        let their_ksq = self.king_sq(them);
        let from = mv.from_sq();
        let to = mv.to_sq();
        let (_, moving_pt) = match self.mailbox[from as usize] {
            Some(p) => p,
            None => return false,
        };
        let placed_pt = mv.promo_piece().unwrap_or(moving_pt);
        let to_bit = 1u64 << to;

        // Direct check from destination square
        let direct = match placed_pt {
            PieceType::Pawn => (pawn_attacks(them, their_ksq) & to_bit) != 0,
            PieceType::Knight => (knight_attacks(their_ksq) & to_bit) != 0,
            PieceType::Bishop => (bishop_attacks(their_ksq, self.all_occ) & to_bit) != 0,
            PieceType::Rook => (rook_attacks(their_ksq, self.all_occ) & to_bit) != 0,
            PieceType::Queen => {
                ((bishop_attacks(their_ksq, self.all_occ) | rook_attacks(their_ksq, self.all_occ))
                    & to_bit)
                    != 0
            }
            PieceType::King => false,
        };
        if direct {
            return true;
        }

        // Discovered check (or castling rook / en-passant discovered check)
        let mut occ_after = (self.all_occ ^ (1u64 << from)) | to_bit;
        if mv.is_ep() {
            let cap_sq = match us {
                Color::White => to - 8,
                Color::Black => to + 8,
            };
            occ_after ^= 1u64 << cap_sq;
        } else if mv.is_castle() {
            let (r_from, r_to) = match to {
                6 => (7u8, 5u8),
                2 => (0u8, 3u8),
                62 => (63u8, 61u8),
                58 => (56u8, 59u8),
                _ => (0, 0),
            };
            occ_after ^= (1u64 << r_from) | (1u64 << r_to);
            if (rook_attacks(their_ksq, occ_after) & (1u64 << r_to)) != 0 {
                return true;
            }
        }

        let bq = self.pieces[us.idx()][PieceType::Bishop.idx()]
            | self.pieces[us.idx()][PieceType::Queen.idx()];
        if bq != 0 && (bishop_attacks(their_ksq, occ_after) & bq & !(1u64 << from)) != 0 {
            return true;
        }
        let rq = self.pieces[us.idx()][PieceType::Rook.idx()]
            | self.pieces[us.idx()][PieceType::Queen.idx()];
        if rq != 0 && (rook_attacks(their_ksq, occ_after) & rq & !(1u64 << from)) != 0 {
            return true;
        }
        false
    }

    /// Static Exchange Evaluation (cp). Positive means favorable for mover.
    pub fn see(&self, mv: Move) -> i32 {
        const VAL: [i32; 6] = [100, 320, 330, 500, 900, 20000];
        let from = mv.from_sq();
        let to = mv.to_sq();

        let mut gain = [0i32; 32];
        let mut d = 0usize;

        let (_, mut moving_pt) = match self.mailbox[from as usize] {
            Some(p) => p,
            None => return 0,
        };
        let target_val = if mv.is_ep() {
            VAL[PieceType::Pawn.idx()]
        } else if let Some((_, cap_pt)) = self.mailbox[to as usize] {
            VAL[cap_pt.idx()]
        } else {
            0
        };

        gain[0] = target_val;
        if let Some(promo) = mv.promo_piece() {
            gain[0] += VAL[promo.idx()] - VAL[PieceType::Pawn.idx()];
            moving_pt = promo;
        }

        let mut occ = self.all_occ ^ (1u64 << from);
        if mv.is_ep() {
            let cap_sq = match self.side {
                Color::White => to - 8,
                Color::Black => to + 8,
            };
            occ ^= 1u64 << cap_sq;
        }

        let mut side = self.side.flip();
        let mut att_val = VAL[moving_pt.idx()];

        let diag_sliders = self.pieces[0][2] | self.pieces[1][2] | self.pieces[0][4] | self.pieces[1][4];
        let ortho_sliders = self.pieces[0][3] | self.pieces[1][3] | self.pieces[0][4] | self.pieces[1][4];

        let mut attackers = self.attackers_to(to, occ) & occ;

        while d < 31 {
            let side_att = attackers & self.occ[side.idx()];
            if side_att == 0 {
                break;
            }
            d += 1;
            gain[d] = att_val - gain[d - 1];
            if (-gain[d - 1]).max(gain[d]) < 0 {
                // Pruning if even standing pat cannot change outcome
            }

            let mut next_sq = 64u8;
            let mut next_pt = PieceType::King;
            for pt_idx in 0..6 {
                let bb = side_att & self.pieces[side.idx()][pt_idx];
                if bb != 0 {
                    next_sq = bb.trailing_zeros() as u8;
                    next_pt = PieceType::from_idx(pt_idx);
                    break;
                }
            }
            if next_sq == 64 {
                break;
            }
            occ ^= 1u64 << next_sq;
            att_val = VAL[next_pt.idx()];
            if next_pt == PieceType::Pawn && (sq_rank(to) == 0 || sq_rank(to) == 7) {
                gain[d] += VAL[PieceType::Queen.idx()] - VAL[PieceType::Pawn.idx()];
                att_val = VAL[PieceType::Queen.idx()];
            }

            // Reveal x-ray sliders
            if matches!(
                next_pt,
                PieceType::Pawn | PieceType::Bishop | PieceType::Queen
            ) {
                attackers |= bishop_attacks(to, occ) & diag_sliders;
            }
            if matches!(next_pt, PieceType::Rook | PieceType::Queen) {
                attackers |= rook_attacks(to, occ) & ortho_sliders;
            }
            attackers &= occ;
            side = side.flip();
        }

        while d > 0 {
            d -= 1;
            gain[d] = -((-gain[d]).max(gain[d + 1]));
        }
        gain[0]
    }
}
