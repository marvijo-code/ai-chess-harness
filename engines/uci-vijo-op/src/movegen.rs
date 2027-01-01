//! Legal move generation. Pins and checks are resolved here, so every move
//! that comes out can be played.

use crate::attacks as att;
use crate::board::Board;
use crate::types::*;

#[inline(always)]
fn push_all(list: &mut MoveList, from: usize, targets: u64, them: u64) {
    let mut caps = targets & them;
    while caps != 0 {
        list.push(Move::new(from, att::pop(&mut caps), CAPTURE));
    }
    let mut quiets = targets & !them;
    while quiets != 0 {
        list.push(Move::new(from, att::pop(&mut quiets), QUIET));
    }
}

fn push_promotions(list: &mut MoveList, from: usize, to: usize, capture: u16, noisy_only: bool) {
    list.push(Move::new(from, to, PROMO | capture | 3));
    if !noisy_only {
        for kind in [0, 2, 1] {
            list.push(Move::new(from, to, PROMO | capture | kind));
        }
    }
}

/// With `noisy_only`: captures and queen promotions. Otherwise every legal move.
pub fn generate(b: &Board, list: &mut MoveList, noisy_only: bool) {
    let us = b.us();
    let them = us ^ 1;
    let own = b.colors[us];
    let enemy = b.colors[them];
    let occ = own | enemy;
    let king = b.king_sq(us);
    let wanted = if noisy_only { enemy } else { !own };

    let mut kt = att::king(king) & wanted;
    while kt != 0 {
        let to = att::pop(&mut kt);
        if !b.is_attacked(to, them, occ ^ 1 << king) {
            list.push(Move::new(king, to, if enemy >> to & 1 != 0 { CAPTURE } else { QUIET }));
        }
    }
    if b.checkers & b.checkers.wrapping_sub(1) != 0 {
        return;
    }
    // In single check, only capturing the checker or blocking helps.
    let resolve = if b.checkers != 0 {
        b.checkers | att::between(king, b.checkers.trailing_zeros() as usize)
    } else {
        !0
    };
    let pinned = b.pinned(us);
    let allowed = |from: usize| {
        if pinned >> from & 1 != 0 { resolve & att::line(king, from) } else { resolve }
    };

    let mut bb = b.of(us, KNIGHT) & !pinned;
    while bb != 0 {
        let from = att::pop(&mut bb);
        push_all(list, from, att::knight(from) & wanted & resolve, enemy);
    }
    bb = b.of(us, BISHOP);
    while bb != 0 {
        let from = att::pop(&mut bb);
        push_all(list, from, att::bishop(from, occ) & wanted & allowed(from), enemy);
    }
    bb = b.of(us, ROOK);
    while bb != 0 {
        let from = att::pop(&mut bb);
        push_all(list, from, att::rook(from, occ) & wanted & allowed(from), enemy);
    }
    bb = b.of(us, QUEEN);
    while bb != 0 {
        let from = att::pop(&mut bb);
        push_all(list, from, att::queen(from, occ) & wanted & allowed(from), enemy);
    }

    let (last, start) = if us == WHITE { (7, 1) } else { (0, 6) };
    let step = |sq: usize| if us == WHITE { sq + 8 } else { sq - 8 };
    bb = b.of(us, PAWN);
    while bb != 0 {
        let from = att::pop(&mut bb);
        let ok = allowed(from);
        let mut caps = att::pawn(us, from) & enemy & ok;
        while caps != 0 {
            let to = att::pop(&mut caps);
            if to >> 3 == last {
                push_promotions(list, from, to, CAPTURE, noisy_only);
            } else {
                list.push(Move::new(from, to, CAPTURE));
            }
        }
        if b.ep != NO_SQ && att::pawn(us, from) >> b.ep & 1 != 0 && b.ep_capture_legal(from) {
            list.push(Move::new(from, b.ep as usize, EN_PASSANT));
        }
        let to = step(from);
        if occ >> to & 1 != 0 {
            continue;
        }
        if to >> 3 == last {
            if ok >> to & 1 != 0 {
                push_promotions(list, from, to, 0, noisy_only);
            }
            continue;
        }
        if noisy_only {
            continue;
        }
        if ok >> to & 1 != 0 {
            list.push(Move::new(from, to, QUIET));
        }
        if from >> 3 == start {
            let two = step(to);
            if occ >> two & 1 == 0 && ok >> two & 1 != 0 {
                list.push(Move::new(from, two, DOUBLE_PUSH));
            }
        }
    }

    if !noisy_only && b.checkers == 0 {
        let safe = |sq: usize| !b.is_attacked(sq, them, occ);
        if b.can_castle(us, true) && occ & 3 << (king + 1) == 0 && safe(king + 1) && safe(king + 2) {
            list.push(Move::new(king, king + 2, CASTLE_K));
        }
        if b.can_castle(us, false) && occ & 7 << (king - 3) == 0 && safe(king - 1) && safe(king - 2) {
            list.push(Move::new(king, king - 2, CASTLE_Q));
        }
    }
}

pub fn legal_moves(b: &Board) -> MoveList {
    let mut list = MoveList::new();
    generate(b, &mut list, false);
    list
}

/// Finds the legal move written in UCI notation.
pub fn parse_move(b: &Board, text: &str) -> Option<Move> {
    legal_moves(b).as_slice().iter().copied().find(|m| m.uci() == text)
}

pub fn perft(b: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let list = legal_moves(b);
    if depth == 1 {
        return list.as_slice().len() as u64;
    }
    list.as_slice().iter().map(|&m| perft(&b.make(m), depth - 1)).sum()
}
