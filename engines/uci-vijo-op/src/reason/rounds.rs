//! Second agenda: no tree, the same questions are asked again one ply deeper
//! each round. The favourite is asked first; every other move is only asked
//! whether it beats the favourite, and not at all while a card rules it out.

use super::builder::Trail;
use super::card::Card;
use super::repair::{Cand, Why};
use super::Mind;
use crate::board::Board;
use crate::types::*;

pub struct Rounds {
    pub moves: Vec<Cand>,
    pub trails: Vec<Trail>,
    pub threat: Option<Card>,
    pub floor: i32,
    pub reach: i32,
}

impl Mind {
    pub(super) fn rounds(&mut self, root: &Board, last: i32, mut told: impl FnMut(&Mind, &Rounds) -> bool) -> Rounds {
        let calm = super::builder::first_look(root);
        let (mut threat, mut pass) = (None, None);
        if !root.in_check() && self.parts.threat {
            let idle = self.look(root, Move::NONE);
            let mut trail = Trail::EMPTY;
            let v = -self.probe(&idle, -INF, INF, 2, 1, &mut trail);
            if !self.stopped {
                pass = Some(v);
                if v <= calm - 60 {
                    threat = Card::build(&idle, Move::NONE, NO_PIECE, v, trail.as_slice(), 2);
                }
            }
        }
        let shown = if self.parts.repair { threat } else { None };
        let mut moves = self.candidates(root, calm, pass, shown.as_ref(), 0);
        moves.sort_by_key(|c| std::cmp::Reverse(c.value));
        let n = moves.len();
        let mut r = Rounds { moves, trails: vec![Trail::EMPTY; n], threat, floor: pass.unwrap_or(-INF), reach: 0 };
        for reach in 1..=last {
            let mut best = -INF;
            for i in 0..n {
                let c = r.moves[i];
                let ruled_out = matches!(c.why, Why::Idle | Why::Loses | Why::Known) && c.child == u32::MAX;
                if self.parts.agenda && i > 0 && ruled_out && reach % 4 != 0 && c.value + 150 <= best {
                    continue;
                }
                let child = self.look(root, c.mv);
                self.keys.push(root.key);
                self.came_by = root.piece_on(c.mv.from()) * 64 + c.mv.to();
                let mut trail = Trail::EMPTY;
                let mut score = -INF;
                if self.is_draw(&child) {
                    score = 0;
                } else {
                    let less = if i > 3 && reach > 3 { 1 + (i > 12) as i32 } else { 0 };
                    if i > 0 {
                        score = -self.probe(&child, -best - 1, -best, reach - 1 - less, 1, &mut trail);
                        if score > best && less > 0 && !self.stopped {
                            score = -self.probe(&child, -best - 1, -best, reach - 1, 1, &mut trail);
                        }
                    }
                    if (i == 0 || score > best) && !self.stopped {
                        score = -self.probe(&child, -INF, -best, reach - 1, 1, &mut trail);
                    }
                }
                self.keys.pop();
                if self.stopped {
                    return r;
                }
                r.moves[i].child = 0;
                r.trails[i] = trail;
                r.moves[i].value = score;
                if score > best {
                    best = score;
                    r.moves[..=i].rotate_right(1);
                    r.trails[..=i].rotate_right(1);
                }
            }
            r.reach = reach;
            if !told(self, &r) || is_mate(best) && reach > MATE - best.abs() {
                break;
            }
        }
        r
    }
}
