//! Static exchange evaluation: does a capture sequence on one square win at
//! least `threshold`?

use crate::attacks as att;
use crate::board::Board;
use crate::types::*;

pub const VALUE: [i32; 7] = [100, 320, 330, 500, 950, 0, 0];

pub fn see_ge(b: &Board, m: Move, threshold: i32) -> bool {
    if m.is_castle() {
        return threshold <= 0;
    }
    let (from, to) = (m.from(), m.to());
    let mut on_square = piece_kind(b.piece_on(from));
    let mut balance = VALUE[b.captured_kind(m)] - threshold;
    if m.is_promotion() {
        on_square = m.promo_kind();
        balance += VALUE[on_square] - VALUE[PAWN];
    }
    if balance < 0 {
        return false;
    }
    balance -= VALUE[on_square];
    if balance >= 0 {
        return true;
    }
    let mut occ = (b.occ() ^ 1 << from) | 1 << to;
    if m.flag() == EN_PASSANT {
        occ ^= 1 << (to ^ 8);
    }
    let diag = b.kinds[BISHOP] | b.kinds[QUEEN];
    let straight = b.kinds[ROOK] | b.kinds[QUEEN];
    let pinned = [b.pinned(WHITE), b.pinned(BLACK)];
    let mut attackers = b.attackers_to(to, occ) & occ;
    let mut side = b.us() ^ 1;
    loop {
        let mut mine = attackers & b.colors[side];
        // A pinned piece may only capture along its pin line.
        let stuck = mine & pinned[side];
        if stuck != 0 && att::line(b.king_sq(side), to) & stuck != stuck {
            mine &= !stuck | att::line(b.king_sq(side), to);
        }
        if mine == 0 {
            break;
        }
        let mut kind = PAWN;
        while mine & b.kinds[kind] == 0 {
            kind += 1;
        }
        if kind == KING && attackers & b.colors[side ^ 1] != 0 {
            break;
        }
        let bb = mine & b.kinds[kind];
        occ ^= bb & bb.wrapping_neg();
        if kind == PAWN || kind == BISHOP || kind == QUEEN {
            attackers |= att::bishop(to, occ) & diag;
        }
        if kind == ROOK || kind == QUEEN {
            attackers |= att::rook(to, occ) & straight;
        }
        attackers &= occ;
        side ^= 1;
        // From the view of the side that now has to recapture.
        balance = -balance - 1 - VALUE[kind];
        if balance >= 0 {
            break;
        }
    }
    // The side to recapture has run out of useful captures and loses.
    side != b.us()
}
