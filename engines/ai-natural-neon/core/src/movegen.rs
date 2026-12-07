use crate::bitboard::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, pop_lsb, queen_attacks,
    rook_attacks, tables, RANK_1, RANK_2, RANK_7, RANK_8,
};
use crate::board::Board;
use crate::types::{
    sq_file, sq_rank, Color, Move, PieceType, CASTLE_BK, CASTLE_BQ, CASTLE_WK, CASTLE_WQ,
    FLAG_CASTLE, FLAG_DOUBLE_PUSH, FLAG_EP, FLAG_NORMAL,
};

#[derive(Clone)]
pub struct MoveList {
    pub moves: [Move; 256],
    pub len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            moves: [Move::NONE; 256],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        self.moves[self.len] = mv;
        self.len += 1;
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

#[inline(always)]
fn push_promotions(list: &mut MoveList, from: u8, to: u8, captures_only: bool) {
    list.push(Move::new(from, to, PieceType::Queen as u8, FLAG_NORMAL));
    if !captures_only {
        list.push(Move::new(from, to, PieceType::Knight as u8, FLAG_NORMAL));
        list.push(Move::new(from, to, PieceType::Rook as u8, FLAG_NORMAL));
        list.push(Move::new(from, to, PieceType::Bishop as u8, FLAG_NORMAL));
    } else {
        list.push(Move::new(from, to, PieceType::Knight as u8, FLAG_NORMAL));
    }
}

pub fn generate_legal_moves(board: &Board, captures_only: bool) -> MoveList {
    let mut list = MoveList::new();
    let us = board.side;
    let them = us.flip();
    let ksq = board.king_sq(us);
    let (checkers, pinned) = board.checkers_and_pins(us);
    let num_checkers = checkers.count_ones();
    let t = tables();

    let our_occ = board.occ[us.idx()];
    let their_occ = board.occ[them.idx()];
    let all_occ = board.all_occ;
    let empty = !all_occ;

    // King moves
    let occ_no_king = all_occ ^ (1u64 << ksq);
    let mut k_targets = king_attacks(ksq) & !our_occ;
    if captures_only && num_checkers == 0 {
        k_targets &= their_occ;
    }
    while k_targets != 0 {
        let to = pop_lsb(&mut k_targets);
        if !board.is_square_attacked_occ(to, them, occ_no_king) {
            list.push(Move::new(ksq, to, 0, FLAG_NORMAL));
        }
    }

    if num_checkers > 1 {
        return list;
    }

    // Castling (only when not in check and not captures_only)
    if num_checkers == 0 && !captures_only {
        match us {
            Color::White => {
                if (board.castling & CASTLE_WK) != 0
                    && (all_occ & ((1u64 << 5) | (1u64 << 6))) == 0
                    && !board.is_square_attacked(5, them)
                    && !board.is_square_attacked(6, them)
                {
                    list.push(Move::new(4, 6, 0, FLAG_CASTLE));
                }
                if (board.castling & CASTLE_WQ) != 0
                    && (all_occ & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                    && !board.is_square_attacked(3, them)
                    && !board.is_square_attacked(2, them)
                {
                    list.push(Move::new(4, 2, 0, FLAG_CASTLE));
                }
            }
            Color::Black => {
                if (board.castling & CASTLE_BK) != 0
                    && (all_occ & ((1u64 << 61) | (1u64 << 62))) == 0
                    && !board.is_square_attacked(61, them)
                    && !board.is_square_attacked(62, them)
                {
                    list.push(Move::new(60, 62, 0, FLAG_CASTLE));
                }
                if (board.castling & CASTLE_BQ) != 0
                    && (all_occ & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                    && !board.is_square_attacked(59, them)
                    && !board.is_square_attacked(58, them)
                {
                    list.push(Move::new(60, 58, 0, FLAG_CASTLE));
                }
            }
        }
    }

    let check_mask = if num_checkers == 1 {
        let csq = checkers.trailing_zeros() as usize;
        checkers | t.between[ksq as usize][csq]
    } else {
        u64::MAX
    };

    let target_mask = if captures_only {
        their_occ & check_mask
    } else {
        !our_occ & check_mask
    };

    // Pawns
    let pawns = board.pieces[us.idx()][PieceType::Pawn.idx()];
    let promo_rank = match us {
        Color::White => RANK_7,
        Color::Black => RANK_2,
    };
    let start_rank = match us {
        Color::White => RANK_2,
        Color::Black => RANK_7,
    };
    let push_dir: i8 = match us {
        Color::White => 8,
        Color::Black => -8,
    };

    // Pawn pushes (non-captures + promo pushes)
    let mut p_push = pawns;
    while p_push != 0 {
        let from = pop_lsb(&mut p_push);
        let from_bit = 1u64 << from;
        let pin_mask = if (pinned & from_bit) != 0 {
            t.line[ksq as usize][from as usize]
        } else {
            u64::MAX
        };

        let to1 = (from as i8 + push_dir) as u8;
        let to1_bit = 1u64 << to1;
        if (empty & to1_bit) != 0 {
            let is_promo = (from_bit & promo_rank) != 0;
            if (to1_bit & check_mask & pin_mask) != 0 {
                if is_promo {
                    push_promotions(&mut list, from, to1, captures_only);
                } else if !captures_only {
                    list.push(Move::new(from, to1, 0, FLAG_NORMAL));
                }
            }
            if !captures_only && (from_bit & start_rank) != 0 {
                let to2 = (to1 as i8 + push_dir) as u8;
                let to2_bit = 1u64 << to2;
                if (empty & to2_bit) != 0 && (to2_bit & check_mask & pin_mask) != 0 {
                    list.push(Move::new(from, to2, 0, FLAG_DOUBLE_PUSH));
                }
            }
        }

        // Pawn captures
        let mut caps = pawn_attacks(us, from) & their_occ & check_mask & pin_mask;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            if (from_bit & promo_rank) != 0 {
                push_promotions(&mut list, from, to, captures_only);
            } else {
                list.push(Move::new(from, to, 0, FLAG_NORMAL));
            }
        }
    }

    // En passant
    if let Some(ep_sq) = board.ep_square {
        let ep_bit = 1u64 << ep_sq;
        let cap_sq = match us {
            Color::White => ep_sq - 8,
            Color::Black => ep_sq + 8,
        };
        let cap_bit = 1u64 << cap_sq;
        // EP resolves check if ep_sq blocks check OR cap_sq is the checker
        if ((ep_bit | cap_bit) & check_mask) != 0 {
            let mut ep_pawns = pawn_attacks(them, ep_sq) & pawns;
            while ep_pawns != 0 {
                let from = pop_lsb(&mut ep_pawns);
                let from_bit = 1u64 << from;
                if (pinned & from_bit) != 0
                    && ((t.line[ksq as usize][from as usize] & ep_bit) == 0)
                {
                    continue;
                }
                // Horizontal discovered check check
                let occ_after_ep = (all_occ ^ from_bit ^ cap_bit) | ep_bit;
                let rq = board.pieces[them.idx()][PieceType::Rook.idx()]
                    | board.pieces[them.idx()][PieceType::Queen.idx()];
                let bq = board.pieces[them.idx()][PieceType::Bishop.idx()]
                    | board.pieces[them.idx()][PieceType::Queen.idx()];
                if (rook_attacks(ksq, occ_after_ep) & rq) != 0
                    || (bishop_attacks(ksq, occ_after_ep) & bq) != 0
                {
                    continue;
                }
                list.push(Move::new(from, ep_sq, 0, FLAG_EP));
            }
        }
    }

    // Knights (pinned knight can never move)
    let mut knights = board.pieces[us.idx()][PieceType::Knight.idx()] & !pinned;
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut att = knight_attacks(from) & target_mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from, to, 0, FLAG_NORMAL));
        }
    }

    // Bishops
    let mut bishops = board.pieces[us.idx()][PieceType::Bishop.idx()];
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let pin_mask = if (pinned & (1u64 << from)) != 0 {
            t.line[ksq as usize][from as usize]
        } else {
            u64::MAX
        };
        let mut att = bishop_attacks(from, all_occ) & target_mask & pin_mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from, to, 0, FLAG_NORMAL));
        }
    }

    // Rooks
    let mut rooks = board.pieces[us.idx()][PieceType::Rook.idx()];
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let pin_mask = if (pinned & (1u64 << from)) != 0 {
            t.line[ksq as usize][from as usize]
        } else {
            u64::MAX
        };
        let mut att = rook_attacks(from, all_occ) & target_mask & pin_mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from, to, 0, FLAG_NORMAL));
        }
    }

    // Queens
    let mut queens = board.pieces[us.idx()][PieceType::Queen.idx()];
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let pin_mask = if (pinned & (1u64 << from)) != 0 {
            t.line[ksq as usize][from as usize]
        } else {
            u64::MAX
        };
        let mut att = queen_attacks(from, all_occ) & target_mask & pin_mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from, to, 0, FLAG_NORMAL));
        }
    }

    let _ = (sq_file, sq_rank, RANK_1, RANK_8);
    list
}

/// Generate only legal quiet (non-capture, non-promotion) moves.
pub fn generate_legal_quiets(board: &Board) -> MoveList {
    let mut list = MoveList::new();
    let us = board.side;
    let them = us.flip();
    let ksq = board.king_sq(us);
    let (checkers, pinned) = board.checkers_and_pins(us);
    let num_checkers = checkers.count_ones();
    let t = tables();

    let all_occ = board.all_occ;
    let empty = !all_occ;

    // Quiet king moves
    let occ_no_king = all_occ ^ (1u64 << ksq);
    let mut k_targets = king_attacks(ksq) & empty;
    while k_targets != 0 {
        let to = pop_lsb(&mut k_targets);
        if !board.is_square_attacked_occ(to, them, occ_no_king) {
            list.push(Move::new(ksq, to, 0, FLAG_NORMAL));
        }
    }

    if num_checkers > 1 {
        return list;
    }

    if num_checkers == 0 {
        match us {
            Color::White => {
                if (board.castling & CASTLE_WK) != 0
                    && (all_occ & ((1u64 << 5) | (1u64 << 6))) == 0
                    && !board.is_square_attacked(5, them)
                    && !board.is_square_attacked(6, them)
                {
                    list.push(Move::new(4, 6, 0, FLAG_CASTLE));
                }
                if (board.castling & CASTLE_WQ) != 0
                    && (all_occ & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                    && !board.is_square_attacked(3, them)
                    && !board.is_square_attacked(2, them)
                {
                    list.push(Move::new(4, 2, 0, FLAG_CASTLE));
                }
            }
            Color::Black => {
                if (board.castling & CASTLE_BK) != 0
                    && (all_occ & ((1u64 << 61) | (1u64 << 62))) == 0
                    && !board.is_square_attacked(61, them)
                    && !board.is_square_attacked(62, them)
                {
                    list.push(Move::new(60, 62, 0, FLAG_CASTLE));
                }
                if (board.castling & CASTLE_BQ) != 0
                    && (all_occ & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                    && !board.is_square_attacked(59, them)
                    && !board.is_square_attacked(58, them)
                {
                    list.push(Move::new(60, 58, 0, FLAG_CASTLE));
                }
            }
        }
    }

    let check_mask = if num_checkers == 1 {
        let csq = checkers.trailing_zeros() as usize;
        checkers | t.between[ksq as usize][csq]
    } else {
        u64::MAX
    };
    let target_mask = empty & check_mask;

    // Quiet pawn pushes (no promotions)
    let promo_rank = match us {
        Color::White => RANK_7,
        Color::Black => RANK_2,
    };
    let start_rank = match us {
        Color::White => RANK_2,
        Color::Black => RANK_7,
    };
    let push_dir: i8 = match us {
        Color::White => 8,
        Color::Black => -8,
    };
    let mut p_push = board.pieces[us.idx()][PieceType::Pawn.idx()] & !promo_rank;
    while p_push != 0 {
        let from = pop_lsb(&mut p_push);
        let from_bit = 1u64 << from;
        let pin_mask = if (pinned & from_bit) != 0 {
            t.line[ksq as usize][from as usize]
        } else {
            u64::MAX
        };
        let to1 = (from as i8 + push_dir) as u8;
        let to1_bit = 1u64 << to1;
        if (empty & to1_bit) != 0 {
            if (to1_bit & check_mask & pin_mask) != 0 {
                list.push(Move::new(from, to1, 0, FLAG_NORMAL));
            }
            if (from_bit & start_rank) != 0 {
                let to2 = (to1 as i8 + push_dir) as u8;
                let to2_bit = 1u64 << to2;
                if (empty & to2_bit) != 0 && (to2_bit & check_mask & pin_mask) != 0 {
                    list.push(Move::new(from, to2, 0, FLAG_DOUBLE_PUSH));
                }
            }
        }
    }

    // Knights
    let mut knights = board.pieces[us.idx()][PieceType::Knight.idx()] & !pinned;
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut att = knight_attacks(from) & target_mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from, to, 0, FLAG_NORMAL));
        }
    }

    // Bishops
    let mut bishops = board.pieces[us.idx()][PieceType::Bishop.idx()];
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let pin_mask = if (pinned & (1u64 << from)) != 0 {
            t.line[ksq as usize][from as usize]
        } else {
            u64::MAX
        };
        let mut att = bishop_attacks(from, all_occ) & target_mask & pin_mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from, to, 0, FLAG_NORMAL));
        }
    }

    // Rooks
    let mut rooks = board.pieces[us.idx()][PieceType::Rook.idx()];
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let pin_mask = if (pinned & (1u64 << from)) != 0 {
            t.line[ksq as usize][from as usize]
        } else {
            u64::MAX
        };
        let mut att = rook_attacks(from, all_occ) & target_mask & pin_mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from, to, 0, FLAG_NORMAL));
        }
    }

    // Queens
    let mut queens = board.pieces[us.idx()][PieceType::Queen.idx()];
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let pin_mask = if (pinned & (1u64 << from)) != 0 {
            t.line[ksq as usize][from as usize]
        } else {
            u64::MAX
        };
        let mut att = queen_attacks(from, all_occ) & target_mask & pin_mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from, to, 0, FLAG_NORMAL));
        }
    }

    list
}

/// Generate legal captures, queen/knight promos, and (optionally) quiet direct checks for qsearch ply 0
pub fn generate_qsearch_moves(board: &Board, include_checks: bool) -> MoveList {
    if board.in_check() {
        return generate_legal_moves(board, false);
    }
    let mut list = generate_legal_moves(board, true);
    if !include_checks {
        return list;
    }

    let us = board.side;
    let them = us.flip();
    let ksq = board.king_sq(us);
    let their_ksq = board.king_sq(them);
    let (_, pinned) = board.checkers_and_pins(us);
    let t = tables();
    let occ = board.all_occ;
    let empty = !occ;

    let diag_check_sq = bishop_attacks(their_ksq, occ) & empty;
    let ortho_check_sq = rook_attacks(their_ksq, occ) & empty;
    let knight_check_sq = knight_attacks(their_ksq) & empty;
    let promo_dest_rank = match us {
        Color::White => RANK_8,
        Color::Black => RANK_1,
    };
    let pawn_check_sq = pawn_attacks(them, their_ksq) & empty & !promo_dest_rank;

    if pawn_check_sq != 0 {
        let promo_rank = match us {
            Color::White => RANK_7,
            Color::Black => RANK_2,
        };
        let start_rank = match us {
            Color::White => RANK_2,
            Color::Black => RANK_7,
        };
        let push_dir: i8 = match us {
            Color::White => 8,
            Color::Black => -8,
        };
        let mut pawns = board.pieces[us.idx()][PieceType::Pawn.idx()] & !promo_rank;
        while pawns != 0 {
            let from = pop_lsb(&mut pawns);
            let from_bit = 1u64 << from;
            let pin_mask = if (pinned & from_bit) != 0 {
                t.line[ksq as usize][from as usize]
            } else {
                u64::MAX
            };
            let to1 = (from as i8 + push_dir) as u8;
            let to1_bit = 1u64 << to1;
            if (empty & to1_bit) != 0 {
                if (to1_bit & pawn_check_sq & pin_mask) != 0 {
                    list.push(Move::new(from, to1, 0, FLAG_NORMAL));
                }
                if (from_bit & start_rank) != 0 {
                    let to2 = (to1 as i8 + push_dir) as u8;
                    let to2_bit = 1u64 << to2;
                    if (to2_bit & pawn_check_sq & pin_mask) != 0 {
                        list.push(Move::new(from, to2, 0, FLAG_DOUBLE_PUSH));
                    }
                }
            }
        }
    }

    if knight_check_sq != 0 {
        let mut knights = board.pieces[us.idx()][PieceType::Knight.idx()] & !pinned;
        while knights != 0 {
            let from = pop_lsb(&mut knights);
            let mut att = knight_attacks(from) & knight_check_sq;
            while att != 0 {
                let to = pop_lsb(&mut att);
                list.push(Move::new(from, to, 0, FLAG_NORMAL));
            }
        }
    }

    if diag_check_sq != 0 {
        let mut bishops = board.pieces[us.idx()][PieceType::Bishop.idx()];
        while bishops != 0 {
            let from = pop_lsb(&mut bishops);
            let pin_mask = if (pinned & (1u64 << from)) != 0 {
                t.line[ksq as usize][from as usize]
            } else {
                u64::MAX
            };
            let mut att = bishop_attacks(from, occ) & diag_check_sq & pin_mask;
            while att != 0 {
                let to = pop_lsb(&mut att);
                list.push(Move::new(from, to, 0, FLAG_NORMAL));
            }
        }
    }

    if ortho_check_sq != 0 {
        let mut rooks = board.pieces[us.idx()][PieceType::Rook.idx()];
        while rooks != 0 {
            let from = pop_lsb(&mut rooks);
            let pin_mask = if (pinned & (1u64 << from)) != 0 {
                t.line[ksq as usize][from as usize]
            } else {
                u64::MAX
            };
            let mut att = rook_attacks(from, occ) & ortho_check_sq & pin_mask;
            while att != 0 {
                let to = pop_lsb(&mut att);
                list.push(Move::new(from, to, 0, FLAG_NORMAL));
            }
        }
    }

    let q_check_sq = diag_check_sq | ortho_check_sq;
    if q_check_sq != 0 {
        let mut queens = board.pieces[us.idx()][PieceType::Queen.idx()];
        while queens != 0 {
            let from = pop_lsb(&mut queens);
            let pin_mask = if (pinned & (1u64 << from)) != 0 {
                t.line[ksq as usize][from as usize]
            } else {
                u64::MAX
            };
            let mut att = queen_attacks(from, occ) & q_check_sq & pin_mask;
            while att != 0 {
                let to = pop_lsb(&mut att);
                list.push(Move::new(from, to, 0, FLAG_NORMAL));
            }
        }
    }

    list
}

pub fn parse_uci_move(board: &Board, uci: &str) -> Option<Move> {
    let legal = generate_legal_moves(board, false);
    let trimmed = uci.trim();
    for &mv in legal.as_slice() {
        if mv.to_uci() == trimmed {
            return Some(mv);
        }
    }
    None
}
