//! Answers one question with a small local check: only captures, checks and
//! answers to checks are played, a few plies deep. Everything quiet is left to
//! the agenda, so this is never a search of all moves.

use super::card::Card;
use super::Mind;
use crate::board::Board;
use crate::classic;
use crate::eval::fade;
use crate::movegen::{generate, legal_moves};
use crate::see::{see_ge, VALUE};
use crate::tt::{Hit, EXACT, LOWER, UPPER};
use crate::types::*;

pub const TRAIL: usize = 8;
const FLOOR: i32 = -6;
/// Per ply, how far ahead is far enough to ask nothing more.
const SURE: i32 = 90;
/// How much better than its card says a move may turn out. Found on the tuning positions.
const SLACK: i32 = 150;
const SLACK_PER_PLY: i32 = 40;
/// Centipawns that a full credit adds to the guess for a quiet move.
pub const CREDIT: i32 = 40;
/// `came_by` after doing nothing.
pub const NOTHING: usize = 768;

/// The line that proves an answer.
#[derive(Clone, Copy)]
pub struct Trail {
    pub moves: [Move; TRAIL],
    pub len: usize,
}

impl Trail {
    pub const EMPTY: Trail = Trail { moves: [Move::NONE; TRAIL], len: 0 };

    pub fn set(&mut self, m: Move, tail: &Trail) {
        self.moves[0] = m;
        let n = tail.len.min(TRAIL - 1);
        self.moves[1..=n].copy_from_slice(&tail.moves[..n]);
        self.len = n + 1;
    }
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

pub fn first_look(b: &Board) -> i32 {
    fade(b, classic::evaluate(b)).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
}

/// The piece is not lost for less where it lands.
#[inline(always)]
fn safe(b: &Board, m: Move) -> bool {
    m.is_capture() && VALUE[b.captured_kind(m)] >= VALUE[piece_kind(b.piece_on(m.from()))] && piece_kind(b.piece_on(m.from())) != KING
        || see_ge(b, m, 0)
}

impl Mind {
    /// A few plies of the moves that the cards propose, then the local check.
    /// Never all moves: a card that already answers a move ends it here.
    pub(super) fn probe(&mut self, b: &Board, alpha: i32, beta: i32, reach: i32, ply: usize, trail: &mut Trail) -> i32 {
        trail.len = 0;
        if reach > 0 && self.is_draw(b) {
            return 0;
        }
        self.keys.push(b.key);
        let score = self.probe_moves(b, alpha, beta, reach, ply, trail);
        self.keys.pop();
        score
    }

    fn probe_moves(&mut self, b: &Board, mut alpha: i32, beta: i32, reach: i32, ply: usize, trail: &mut Trail) -> i32 {
        if reach <= 0 || ply >= MAX_PLY - 20 {
            return self.check(b, alpha, beta, 0, ply, trail);
        }
        let before = alpha;
        let hit = self.shared.table.probe(b.key, ply);
        if let Some(h) = hit {
            let fits = h.bound == EXACT || h.bound == LOWER && h.score >= beta || h.bound == UPPER && h.score <= alpha;
            if h.depth >= reach && fits {
                if h.mv != Move::NONE {
                    trail.set(h.mv, &Trail::EMPTY);
                }
                return h.score;
            }
        }
        let known = hit.map_or(Move::NONE, |h| h.mv);
        let calm = match hit {
            Some(h) if h.eval != NO_SCORE => h.eval,
            _ => first_look(b),
        };
        self.tally.questions += 1;
        // Far enough ahead that no small thing wrong here can matter.
        if !b.in_check() && beta - alpha == 1 && reach <= 7 && !is_mate(beta) && calm - SURE * reach >= beta {
            return (calm + beta) / 2;
        }
        let (mut pass, mut threat) = (None, None);
        let mut best = -MATE + ply as i32;
        // Behind already, or the other side just did nothing: the question has no news in it.
        let idle_known = calm < alpha || self.came_by == NOTHING;
        if !b.in_check() && self.parts.threat && idle_known {
            pass = Some(calm);
        } else if !b.in_check() && self.parts.threat {
            let idle = self.look(b, Move::NONE);
            let last = std::mem::replace(&mut self.came_by, NOTHING);
            let mut tail = Trail::EMPTY;
            let low = alpha.max(-MATE_BOUND);
            let bar = low.min(calm - 400).max(low - 250);
            let v = -self.probe(&idle, -beta, -bar, reach - 3 - reach / 4, ply + 1, &mut tail);
            self.came_by = last;
            if self.stopped {
                return 0;
            }
            if b.has_pieces(b.us()) {
                if v >= beta {
                    return v;
                }
                best = v;
                alpha = alpha.max(v);
            }
            pass = Some(v);
            if v <= calm - 60 {
                threat = Card::build(&idle, Move::NONE, NO_PIECE, v, tail.as_slice(), 1);
            }
        }
        let shown = if self.parts.repair { threat } else { None };
        let mut moves = self.candidates(b, calm, pass, shown.as_ref(), reach);
        let last = self.came_by;
        for c in &mut moves {
            if !c.mv.is_noisy() {
                c.value += self.store.answer_credit(last, b, c.mv) * CREDIT / 1024;
            }
        }
        if moves.is_empty() {
            return if b.in_check() { -MATE + ply as i32 } else { 0 };
        }
        let width = 5 + 2 * reach as usize;
        for i in 0..moves.len().min(width) {
            let top = (i..moves.len())
                .max_by_key(|&j| (if moves[j].mv == known { INF } else { moves[j].value }, std::cmp::Reverse(j)))
                .unwrap();
            moves.swap(i, top);
            let c = moves[i];
            if best > -MATE_BOUND && c.mv != known && c.value + SLACK + SLACK_PER_PLY * reach <= alpha {
                break;
            }
            let child = self.look(b, c.mv);
            let came = b.piece_on(c.mv.from()) * 64 + c.mv.to();
            self.came_by = came;
            let mut tail = Trail::EMPTY;
            let mut score = -INF;
            // Later and weaker looking moves get a lighter question first.
            let light = reach >= 2 && i >= 2 && !child.in_check() && !(i < 5 && c.mv.is_noisy());
            let less = if light {
                let credit = if c.mv.is_noisy() { 0 } else { self.store.answer_credit(last, b, c.mv) + self.store.credit(b, c.mv) };
                let steps = self.reductions.get(c.mv.is_noisy(), reach, i as i32) - credit - 1024 * (beta - alpha > 1) as i32;
                (steps / 1024).clamp(0, reach - 1)
            } else {
                0
            };
            if i > 0 && (beta - alpha > 1 || less > 0) {
                score = -self.probe(&child, -alpha - 1, -alpha, reach - 1 - less, ply + 1, &mut tail);
                if score > alpha && less > 0 {
                    self.came_by = came;
                    score = -self.probe(&child, -alpha - 1, -alpha, reach - 1, ply + 1, &mut tail);
                }
            }
            if i == 0 || beta - alpha == 1 && less == 0 || score > alpha && score < beta {
                self.came_by = came;
                score = -self.probe(&child, -beta, -alpha, reach - 1, ply + 1, &mut tail);
            }
            if self.stopped {
                return 0;
            }
            if self.parts.reuse && score <= alpha && reach >= 2 && !is_mate(score) {
                let piece = b.piece_on(c.mv.from());
                if let Some(card) = Card::build(&child, c.mv, piece, score, tail.as_slice(), reach - 1 - less) {
                    self.store.keep(card);
                }
            }
            if score > best {
                best = score;
                trail.set(c.mv, &tail);
                alpha = alpha.max(score);
                if score >= beta {
                    if !c.mv.is_noisy() {
                        self.store.praise(last, b, c.mv, reach);
                        for t in &moves[..i] {
                            self.store.blame(last, b, t.mv, reach);
                        }
                    }
                    break;
                }
            }
        }
        let bound = if best >= beta { LOWER } else if best > before { EXACT } else { UPPER };
        let mv = trail.as_slice().first().copied().unwrap_or(Move::NONE);
        self.shared.table.store(b.key, ply, Hit { mv, score: best, eval: calm, depth: reach, bound, pv: false });
        best
    }

    fn check(&mut self, b: &Board, mut alpha: i32, beta: i32, reach: i32, ply: usize, trail: &mut Trail) -> i32 {
        trail.len = 0;
        let cornered = b.in_check();
        let hit = self.shared.table.probe(b.key, ply);
        if let Some(h) = hit {
            if h.bound == EXACT || h.bound == LOWER && h.score >= beta || h.bound == UPPER && h.score <= alpha {
                if h.mv != Move::NONE {
                    trail.set(h.mv, &Trail::EMPTY);
                }
                return h.score;
            }
        }
        let before = alpha;
        let stand = match hit {
            Some(h) if h.eval != NO_SCORE => h.eval,
            _ => first_look(b),
        };
        let mut best = -MATE + ply as i32;
        let mut moves = [(0i32, Move::NONE); 100];
        let mut n = 0;
        if cornered && reach > FLOOR {
            for &m in legal_moves(b).as_slice() {
                let gain = VALUE[b.captured_kind(m)];
                moves[n] = (if safe(b, m) { 2000 + gain } else { gain }, m);
                n += 1;
            }
            if n == 0 {
                return best;
            }
        } else {
            best = stand;
            if best >= beta || reach <= FLOOR || ply >= MAX_PLY - 2 {
                return best;
            }
            alpha = alpha.max(best);
            let mut list = MoveList::new();
            generate(b, &mut list, true);
            for &m in list.as_slice() {
                if m.is_promotion() && m.promo_kind() != QUEEN
                    || !m.is_promotion() && stand + 150 + VALUE[b.captured_kind(m)] <= alpha
                    || !safe(b, m)
                {
                    continue;
                }
                let kind = piece_kind(b.piece_on(m.from())) as i32;
                if n == moves.len() {
                    break;
                }
                moves[n] = (16 * VALUE[b.captured_kind(m)] + 8000 * m.is_promotion() as i32 - kind, m);
                n += 1;
            }
        }
        for i in 0..n {
            let top = (i..n).max_by_key(|&j| (moves[j].0, std::cmp::Reverse(j))).unwrap();
            moves.swap(i, top);
            let m = moves[i].1;
            // One good answer and one more are enough to judge an escape from check.
            if cornered && i >= 3 && best > -MATE_BOUND && moves[i].0 < 2100 {
                break;
            }
            let child = self.look(b, m);
            let mut tail = Trail::EMPTY;
            let score = -self.check(&child, -beta, -alpha, reach - 1, ply + 1, &mut tail);
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                trail.set(m, &tail);
                if score >= beta {
                    break;
                }
                alpha = alpha.max(score);
            }
        }
        let bound = if best >= beta { LOWER } else if best > before { EXACT } else { UPPER };
        let mv = trail.as_slice().first().copied().unwrap_or(Move::NONE);
        self.shared.table.store(b.key, ply, Hit { mv, score: best, eval: stand, depth: 0, bound, pv: false });
        best
    }
}
