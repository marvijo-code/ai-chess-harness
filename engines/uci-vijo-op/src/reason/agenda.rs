//! The agenda decides which move is asked about next, and how deeply. It works
//! in rounds: the favourite gets the next question first, one ply deeper than
//! before. Every other move is only asked "do you beat the favourite?", and not
//! at all while a card says that it cannot.

use std::time::Instant;

use super::builder::{first_look, Trail};
use super::card::Card;
use super::repair::{Cand, Why};
use super::{Mind, Tally};
use crate::board::Board;
use crate::movegen::legal_moves;
use crate::search::{Limits, Outcome};
use crate::types::*;

const MAX_REACH: i32 = 60;
/// Moves that a card rules out are checked again every so many rounds.
const RECHECK: i32 = 4;

/// What is known about the moves at the root, best first.
pub struct Desk {
    pub board: Board,
    pub moves: Vec<Cand>,
    pub trails: Vec<Trail>,
    /// What hits us if we do nothing.
    pub threat: Option<Card>,
    /// What doing nothing keeps.
    pub floor: i32,
    pub reach: i32,
}

impl Mind {
    fn desk(&mut self, root: &Board) -> Desk {
        let calm = first_look(root);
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
        let trails = vec![Trail::EMPTY; moves.len()];
        Desk { board: *root, moves, trails, threat, floor: pass.unwrap_or(-INF), reach: 0 }
    }

    /// One root move: does it beat `best`? With an open window for the favourite.
    fn ask(&mut self, root: &Board, m: Move, guess: i32, best: i32, rank: usize, reach: i32, trail: &mut Trail) -> i32 {
        let child = self.look(root, m);
        self.keys.push(root.key);
        self.came_by = root.piece_on(m.from()) * 64 + m.to();
        let came = self.came_by;
        let mut score = -INF;
        if self.is_draw(&child) {
            score = 0;
        } else {
            let less = if rank > 3 && reach > 3 { 1 + (rank > 12) as i32 } else { 0 };
            if rank > 0 {
                score = -self.probe(&child, -best - 1, -best, reach - 1 - less, 1, trail);
                if score > best && less > 0 && !self.stopped {
                    self.came_by = came;
                    score = -self.probe(&child, -best - 1, -best, reach - 1, 1, trail);
                }
            }
            if (rank == 0 || score > best) && !self.stopped {
                // First a narrow window around what we expect, wider only when it misses.
                let mut margin = 40;
                let near = if rank == 0 { guess } else { best + margin };
                loop {
                    let narrow = reach >= 4 && !is_mate(near) && margin < 400;
                    let (low, high) = if narrow { ((near - margin).max(best), near + margin) } else { (best, INF) };
                    self.came_by = came;
                    score = -self.probe(&child, -high, -low, reach - 1, 1, trail);
                    if self.stopped || (score > low || low == best) && score < high || !narrow {
                        break;
                    }
                    margin *= 4;
                }
            }
        }
        self.keys.pop();
        score
    }

    /// Can this move still change the choice? Not while its card keeps it well below.
    fn open_question(&self, c: &Cand, best: i32, reach: i32) -> bool {
        let ruled_out = matches!(c.why, Why::Idle | Why::Loses | Why::Known) && !c.asked && c.value + 150 <= best;
        !self.parts.agenda || !ruled_out || reach % RECHECK == 0
    }

    pub fn think(&mut self, root: &Board, past: &[u64], limits: Limits, start: Instant, info: bool) -> Outcome {
        self.limits = limits;
        self.start = start;
        self.nodes = 0;
        self.stopped = false;
        self.tally = Tally::default();
        self.keys.clear();
        self.keys.extend_from_slice(past);
        self.game = past.len();
        if !self.parts.persist {
            self.store.clear();
        }
        let legal = legal_moves(root);
        let mut out = Outcome { best: Move::NONE, ponder: Move::NONE, score: 0, depth: 0, nodes: 0 };
        if legal.as_slice().is_empty() {
            out.score = if root.in_check() { -MATE } else { 0 };
            return out;
        }
        let mut d = self.desk(root);
        let last = self.limits.depth.unwrap_or(MAX_REACH).clamp(1, MAX_REACH);
        let mut stable = 0;
        for reach in 1..=last {
            let favourite = d.moves[0].mv;
            let before = d.moves[0].value;
            let mut best = -INF;
            for i in 0..d.moves.len() {
                if i > 0 && !self.open_question(&d.moves[i], best, reach) {
                    continue;
                }
                let mut trail = Trail::EMPTY;
                let score = self.ask(root, d.moves[i].mv, before, best, i, reach, &mut trail);
                if self.stopped {
                    break;
                }
                d.moves[i].asked = true;
                d.moves[i].value = score;
                d.trails[i] = trail;
                if score > best {
                    best = score;
                    d.moves[..=i].rotate_right(1);
                    d.trails[..=i].rotate_right(1);
                }
            }
            if self.stopped {
                break;
            }
            d.reach = reach;
            stable = if d.moves[0].mv == favourite { stable + 1 } else { 0 };
            if info {
                self.report(&d);
            }
            if is_mate(best) && reach > MATE - best.abs() || self.settled(&d, stable, before - best) {
                break;
            }
        }
        out.best = d.moves[0].mv;
        out.score = d.moves[0].value;
        out.ponder = d.trails[0].as_slice().first().copied().unwrap_or(Move::NONE);
        if !legal_moves(&root.make(out.best)).as_slice().contains(&out.ponder) {
            out.ponder = Move::NONE;
        }
        out.depth = d.reach;
        out.nodes = self.nodes;
        if info {
            let t = &self.tally;
            println!(
                "info string questions {} answered by threat {} exchange {} reuse {} cards kept {}",
                t.questions, t.by_threat, t.by_exchange, t.by_reuse, self.store.len()
            );
            if self.parts.explain {
                println!("info string COMMENT {}", super::explain::sentence(&d));
            }
        }
        out
    }

    /// Clock: stop when another round would not fit or nothing changes any more.
    fn settled(&self, d: &Desk, stable: i32, drop: i32) -> bool {
        let Some(soft) = self.limits.soft else { return false };
        if d.moves.len() == 1 && d.reach >= 6 {
            return true;
        }
        let calm = [1.3, 1.0, 0.85, 0.7][stable.min(3) as usize] + (drop as f64 / 100.0).clamp(0.0, 0.5);
        self.start.elapsed().as_secs_f64() > soft.as_secs_f64() * calm
    }

    fn report(&self, d: &Desk) {
        let c = &d.moves[0];
        let ms = self.start.elapsed().as_millis().max(1) as u64;
        let score = if is_mate(c.value) {
            let plies = MATE - c.value.abs();
            format!("mate {}", if c.value > 0 { (plies + 1) / 2 } else { -(plies / 2) })
        } else {
            format!("cp {}", c.value)
        };
        let pv: Vec<String> = std::iter::once(c.mv).chain(d.trails[0].as_slice().iter().copied()).map(|m| m.uci()).collect();
        println!("info depth {} score {score} nodes {} nps {} time {ms} pv {}", d.reach, self.nodes, self.nodes * 1000 / ms, pv.join(" "));
    }
}
