//! One plain sentence about the chosen move, filled in from the deciding card.
//! Every line in it is replayed on the board first; a claim that does not come
//! true in the replay is not made. `tools/check_comments.py` checks the text again.

use super::agenda::Desk;
use super::card::{After, Card};
use crate::attacks as att;
use crate::board::Board;
use crate::movegen::legal_moves;
use crate::see::see_ge;
use crate::types::*;

const POINTS: [i32; 7] = [1, 3, 3, 5, 9, 0, 0];
const NAMES: [&str; 6] = ["pawn", "knight", "bishop", "rook", "queen", "king"];

/// Standard short notation.
pub fn san(b: &Board, m: Move) -> String {
    let child = b.make(m);
    let end = match (child.in_check(), legal_moves(&child).as_slice().is_empty()) {
        (true, true) => "#",
        (true, false) => "+",
        _ => "",
    };
    if m.is_castle() {
        return format!("{}{end}", if m.flag() == CASTLE_K { "O-O" } else { "O-O-O" });
    }
    let kind = piece_kind(b.piece_on(m.from()));
    let (from, to) = (sq_name(m.from()), sq_name(m.to()));
    let takes = if m.is_capture() { "x" } else { "" };
    if kind == PAWN {
        let file = if m.is_capture() { &from[..1] } else { "" };
        let promo = if m.is_promotion() { ["=N", "=B", "=R", "=Q"][m.promo_kind() - KNIGHT] } else { "" };
        return format!("{file}{takes}{to}{promo}{end}");
    }
    let rivals: Vec<usize> = legal_moves(b)
        .as_slice()
        .iter()
        .filter(|o| o.to() == m.to() && o.from() != m.from() && piece_kind(b.piece_on(o.from())) == kind)
        .map(|o| o.from())
        .collect();
    let origin = if rivals.is_empty() {
        ""
    } else if rivals.iter().all(|r| r & 7 != m.from() & 7) {
        &from[..1]
    } else if rivals.iter().all(|r| r >> 3 != m.from() >> 3) {
        &from[1..]
    } else {
        &from[..]
    };
    format!("{}{origin}{takes}{to}{end}", b"PNBRQK"[kind] as char)
}

fn points(b: &Board, side: usize) -> i32 {
    (PAWN..KING).map(|k| POINTS[k] * (b.of(side, k).count_ones() as i32 - b.of(side ^ 1, k).count_ones() as i32)).sum()
}

/// What a line really does, seen by the side that starts it.
struct Proof {
    text: String,
    mate: bool,
    gain: i32,
}

/// Replays a line. Proof is mate, or material that is won and still won at the end
/// of the line, with nothing left for the other side to take back.
fn replay(start: &Board, line: &[Move]) -> Option<Proof> {
    let side = start.us();
    let base = points(start, side);
    let mut b = *start;
    let mut words = Vec::new();
    let mut won: Option<Proof> = None;
    for (i, &m) in line.iter().enumerate() {
        if !legal_moves(&b).as_slice().contains(&m) {
            return None;
        }
        words.push(san(&b, m));
        b = b.make(m);
        if i % 2 == 0 {
            if b.in_check() && legal_moves(&b).as_slice().is_empty() {
                return Some(Proof { text: words.join(" "), mate: true, gain: 0 });
            }
            continue;
        }
        let gain = points(&b, side) - base;
        match &won {
            Some(p) if gain >= p.gain => {}
            _ if gain >= 1 => won = Some(Proof { text: words.join(" "), mate: false, gain }),
            _ => won = None,
        }
    }
    // `side` is to move after an even number of moves. Could the other side take something back?
    if line.len() % 2 == 1 || b.in_check() {
        return won.filter(|_| points(&b, side) > base);
    }
    let idle = b.make_null();
    let back = legal_moves(&idle).as_slice().iter().any(|&m| m.is_noisy() && see_ge(&idle, m, 100));
    won.filter(|_| !back)
}

fn plural(n: i32) -> String {
    format!("{n} point{} of material", if n == 1 { "" } else { "s" })
}

/// How the move disturbs the card, or None when it does not.
fn cure(b: &Board, card: &Card, m: Move) -> Option<String> {
    let hit = card.line[0];
    let kind = piece_kind(b.piece_on(m.from()));
    let after = After::of(b, m);
    if m.is_capture() && m.flag() != EN_PASSANT && m.to() == hit.from() {
        return Some(format!("it takes the {} on {}", NAMES[b.captured_kind(m)], sq_name(m.to())));
    }
    if m.from() == hit.to() && hit.is_capture() {
        return Some(format!("it moves the {} away from {}", NAMES[kind], sq_name(m.from())));
    }
    if att::between(hit.from(), hit.to()) >> m.to() & 1 != 0 && piece_kind(b.piece_on(hit.from())) != KNIGHT {
        return Some(format!("it blocks on {}", sq_name(m.to())));
    }
    if after.attackers(hit.to()) >> m.to() & 1 != 0 {
        return Some(format!("it guards {}", sq_name(hit.to())));
    }
    None
}

fn threat_sentence(b: &Board, card: &Card, m: Move) -> Option<String> {
    let idle = b.make_null();
    let proof = replay(&idle, &card.line[..card.len as usize])?;
    let how = cure(b, card, m)?;
    // Is the blow really gone after our move?
    let next = b.make(m);
    let hit = card.line[0];
    let still = legal_moves(&next).as_slice().iter().copied().find(|x| x.from() == hit.from() && x.to() == hit.to());
    if let Some(x) = still {
        let then = next.make(x);
        let mates = then.in_check() && legal_moves(&then).as_slice().is_empty();
        if mates || !proof.mate && see_ge(&next, x, 100) {
            return None;
        }
    }
    let first = san(&idle, hit);
    let cost = if proof.mate {
        if card.line[1] == Move::NONE || proof.text == first { "mate".to_string() } else { format!("mate after {}", proof.text) }
    } else {
        format!("a loss of {} after {}", plural(proof.gain), proof.text)
    };
    Some(format!("{} answers the threat {first}, {cost}: {how}.", san(b, m)))
}

pub fn sentence(d: &Desk) -> String {
    let b = &d.board;
    let chosen = &d.moves[0];
    let best = chosen.mv;
    let name = san(b, best);
    let reply = d.trails[0].as_slice();
    let mut line = vec![best];
    line.extend_from_slice(reply);
    if let Some(p) = replay(b, &line) {
        if p.mate {
            return if p.text == name { format!("{name} is mate.") } else { format!("{name} forces mate: {}.", p.text) };
        }
        if chosen.value > d.floor.max(-MATE) + 60 || p.gain >= 2 {
            return format!("{name} wins {}: {}.", plural(p.gain), p.text);
        }
    }
    if let Some(text) = d.threat.as_ref().and_then(|t| threat_sentence(b, t, best)) {
        return text;
    }
    // The most tempting move that fails, and why.
    for (c, trail) in d.moves.iter().zip(&d.trails).skip(1).filter(|(c, _)| c.asked && c.value <= chosen.value - 50).take(8) {
        let after = b.make(c.mv);
        if let Some(p) = replay(&after, trail.as_slice()) {
            let why = if p.mate { format!("{} is mate", p.text) } else { format!("{} costs {}", p.text, plural(p.gain)) };
            return format!("{name} is better than {}, which fails: {why}.", san(b, c.mv));
        }
    }
    let after = b.make(best);
    match reply.first() {
        Some(&r) if legal_moves(&after).as_slice().contains(&r) => {
            format!("{name}: no card shows anything wrong with it, the expected answer is {}.", san(&after, r))
        }
        _ => format!("{name}: no card shows anything wrong with it."),
    }
}
