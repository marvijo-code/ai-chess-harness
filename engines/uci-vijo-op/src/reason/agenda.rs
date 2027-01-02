//! The agenda. Open questions live in a tree; each step follows the moves that
//! can still change the choice at the root and asks exactly one new question
//! there. Answers go back up: a position is worth its best answered move, and
//! at least what doing nothing keeps.

use std::time::Instant;

use super::builder::{first_look, Trail};
use super::card::Card;
use super::repair::Cand;
use super::{Mind, Tally};
use crate::board::Board;
use crate::movegen::legal_moves;
use crate::search::{Limits, Outcome};
use crate::types::*;

const NONE: u32 = u32::MAX;
/// How much an unexplored move is favoured over a better looking known one.
/// A threat is worth a card when doing nothing costs this much.
const THREAT_COST: i32 = 60;
const MAX_TREE: usize = 2_000_000;

pub struct Spot {
    pub board: Board,
    /// For the side to move.
    pub value: i32,
    /// Questions asked below this position.
    pub effort: u32,
    /// What the first question said. Holds until enough moves were asked.
    pub first: i32,
    pub opened: bool,
    /// Game over or a certain draw.
    pub closed: bool,
    /// What doing nothing keeps, a lower bound when there is no zugzwang.
    pub floor: i32,
    pub threat: Option<Card>,
    pub moves: Vec<Cand>,
    pub trail: Trail,
}

pub struct Tree {
    pub spots: Vec<Spot>,
}

fn certain(v: i32, scale: f32) -> f32 {
    let x = v as f32 / scale;
    x / (1.0 + x.abs())
}

impl Mind {
    /// A new position in the tree, with its first question answered.
    fn add(&mut self, tree: &mut Tree, board: Board, ply: usize) -> u32 {
        let mut s = Spot {
            board,
            value: 0,
            effort: 1,
            first: 0,
            opened: false,
            closed: false,
            floor: -INF,
            threat: None,
            moves: Vec::new(),
            trail: Trail::EMPTY,
        };
        if ply > 0 && self.is_draw(&board) {
            s.closed = true;
        } else {
            let (value, trail) = self.question(&board, ply);
            s.value = value;
            s.trail = trail;
            s.closed = is_mate(value) && legal_moves(&board).as_slice().is_empty();
            if !s.closed && !board.in_check() && legal_moves(&board).as_slice().is_empty() {
                s.closed = true;
                s.value = 0;
            }
        }
        s.first = s.value;
        tree.spots.push(s);
        (tree.spots.len() - 1) as u32
    }

    /// Ask what happens if we do nothing, then let the cards propose the moves.
    fn open(&mut self, tree: &mut Tree, at: u32, ply: usize) {
        let board = tree.spots[at as usize].board;
        let calm = first_look(&board);
        let (mut pass, mut threat, mut floor) = (None, None, -INF);
        if !board.in_check() && self.parts.threat {
            let idle = self.look(&board, Move::NONE);
            let (v, trail) = self.question(&idle, ply + 1);
            if self.stopped {
                return;
            }
            pass = Some(-v);
            if board.has_pieces(board.us()) {
                floor = -v;
            }
            if -v <= calm - THREAT_COST {
                threat = Card::build(&idle, Move::NONE, NO_PIECE, -v, trail.as_slice(), 1);
            }
        }
        let shown = if self.parts.repair { threat.as_ref() } else { None };
        let mut moves = self.candidates(&board, calm, pass, shown, 0);
        if super::tune(12, 1.0) > 0.0 {
            let (first, trail) = (tree.spots[at as usize].first, tree.spots[at as usize].trail);
            if let Some(c) = trail.as_slice().first().and_then(|&m| moves.iter_mut().find(|c| c.mv == m)) {
                c.value = first;
                c.weight = c.weight.max(super::tune(13, 0.5));
            }
        }
        let s = &mut tree.spots[at as usize];
        s.opened = true;
        s.floor = floor;
        s.threat = threat;
        s.moves = moves;
    }

    /// The move whose answer can still change the choice here.
    fn pick(&self, s: &Spot, tree: &Tree) -> usize {
        let total = (s.effort as f32).sqrt();
        let (doubt, scale, least) = (super::tune(0, 1.6), super::tune(1, 250.0), super::tune(2, 0.002));
        let mut best = (f32::MIN, 0);
        for (i, c) in s.moves.iter().enumerate() {
            let n = if c.child == NONE { 0 } else { tree.spots[c.child as usize].effort };
            let key = if self.parts.agenda {
                certain(c.value, scale) + doubt * c.weight.max(least) * total / (1 + n) as f32
            } else {
                c.weight.max(0.002).sqrt() / (1 + n) as f32
            };
            if key > best.0 {
                best = (key, i);
            }
        }
        best.1
    }

    /// One step: walk down, ask one question, carry the answer back up.
    fn step(&mut self, tree: &mut Tree, path: &mut Vec<(u32, usize)>) {
        path.clear();
        let mut at = 0u32;
        loop {
            if !tree.spots[at as usize].opened {
                self.open(tree, at, path.len());
                if self.stopped {
                    break;
                }
            }
            let i = self.pick(&tree.spots[at as usize], tree);
            let c = tree.spots[at as usize].moves[i];
            path.push((at, i));
            self.keys.push(tree.spots[at as usize].board.key);
            if c.child != NONE {
                at = c.child;
                if tree.spots[at as usize].closed || path.len() >= MAX_PLY - 20 {
                    tree.spots[at as usize].effort += 1;
                    break;
                }
                continue;
            }
            let child = self.look(&tree.spots[at as usize].board.clone(), c.mv);
            let id = self.add(tree, child, path.len());
            if self.stopped {
                tree.spots.pop();
                break;
            }
            tree.spots[at as usize].moves[i].child = id;
            break;
        }
        self.keys.truncate(self.keys.len() - path.len());
        if self.stopped {
            return;
        }
        for &(at, i) in path.iter().rev() {
            self.carry(tree, at, i);
        }
    }

    /// Takes over the answer of move `i`, and keeps the reason when it fails.
    fn carry(&mut self, tree: &mut Tree, at: u32, i: usize) {
        let c = tree.spots[at as usize].moves[i];
        let child = &tree.spots[c.child as usize];
        let value = -child.value;
        let s = &tree.spots[at as usize];
        let calm = if s.floor > -INF { s.floor.max(s.value - 200) } else { s.value };
        if self.parts.reuse && value < calm - 80 && (child.effort == 1 || value < c.value - 60) {
            let line = principal(tree, c.child);
            let piece = s.board.piece_on(c.mv.from());
            if let Some(card) = Card::build(&child.board, c.mv, piece, value, line.as_slice(), child.effort.ilog2() as i32) {
                self.store.keep(card);
            }
        }
        let s = &mut tree.spots[at as usize];
        s.moves[i].value = value;
        s.effort += 1;
        let asked = s.moves.iter().filter(|c| c.child != NONE).map(|c| c.value).max().unwrap_or(-INF);
        let count = s.moves.iter().filter(|c| c.child != NONE).count();
        let asked = if (count as f32) < super::tune(14, 3.0) && !is_mate(asked) { asked.max(s.first) } else { asked };
        s.value = if super::tune(5, 1.0) > 0.0 && s.floor > -MATE_BOUND && !is_mate(asked) { asked.max(s.floor) } else { asked };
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
        let legal = legal.as_slice();
        let mut out = Outcome { best: Move::NONE, ponder: Move::NONE, score: 0, depth: 0, nodes: 0 };
        if legal.is_empty() {
            out.score = if root.in_check() { -MATE } else { 0 };
            return out;
        }
        out.best = legal[0];
        if super::tune(15, 0.0) > 0.0 {
            let r = self.rounds(root, 60, |me, r| {
                if info {
                    let pv: Vec<String> = std::iter::once(r.moves[0].mv).chain(r.trails[0].as_slice().iter().copied()).map(|m| m.uci()).collect();
                    println!("info depth {} score cp {} nodes {} time {} pv {}", r.reach, r.moves[0].value, me.nodes, me.start.elapsed().as_millis(), pv.join(" "));
                }
                true
            });
            out.best = r.moves[0].mv;
            out.score = r.moves[0].value;
            out.depth = r.reach;
            out.nodes = self.nodes;
            return out;
        }
        let mut tree = Tree { spots: Vec::with_capacity(1 << 12) };
        self.add(&mut tree, *root, 0);
        tree.spots[0].closed = false;
        let most = self.limits.depth.map_or(MAX_TREE, |d| 1usize << (d + 4).clamp(1, 20));
        let mut path = Vec::with_capacity(64);
        let mut next_report = 64;
        while !self.stopped && tree.spots.len() < most {
            self.step(&mut tree, &mut path);
            let s = &tree.spots[0];
            if s.effort as usize >= next_report {
                next_report *= 2;
                if info {
                    self.report(&tree);
                }
            }
            if s.effort & 15 == 0 && self.settled(&tree) {
                break;
            }
            if s.effort > 400_000_000 {
                break;
            }
        }
        if let Some(i) = choice(&tree) {
            let c = &tree.spots[0].moves[i];
            out.best = c.mv;
            out.score = c.value;
            let line = principal(&tree, c.child);
            out.ponder = line.as_slice().first().copied().unwrap_or(Move::NONE);
            if out.ponder != Move::NONE && !legal_moves(&root.make(out.best)).as_slice().contains(&out.ponder) {
                out.ponder = Move::NONE;
            }
        }
        out.depth = tree.spots.len().ilog2() as i32;
        out.nodes = self.nodes;
        if info {
            self.report(&tree);
            let t = &self.tally;
            println!(
                "info string questions {} answered by threat {} exchange {} reuse {} cards kept {}",
                t.questions, t.by_threat, t.by_exchange, t.by_reuse, self.store.len()
            );
            if super::tune(10, 0.0) > 0.0 {
                for c in &tree.spots[0].moves {
                    println!("info string ROOT {} {} {} {:?}", c.mv.uci(), c.value, if c.child == NONE { 0 } else { tree.spots[c.child as usize].effort }, c.why);
                }
            }
            if self.parts.explain {
                if let Some(text) = super::explain::sentence(&tree, out.best) {
                    println!("info string COMMENT {text}");
                }
            }
        }
        out
    }

    /// Clock: stop when the time is used, or when nothing can change the choice any more.
    fn settled(&self, tree: &Tree) -> bool {
        let Some(soft) = self.limits.soft else { return false };
        let used = self.start.elapsed().as_secs_f64() / soft.as_secs_f64().max(1e-6);
        let s = &tree.spots[0];
        if s.moves.len() == 1 {
            return used > 0.1;
        }
        let most = s.moves.iter().map(|c| if c.child == NONE { 0 } else { tree.spots[c.child as usize].effort }).max().unwrap_or(0);
        let share = most as f64 / s.effort.max(1) as f64;
        used > 1.6 - share
    }

    fn report(&self, tree: &Tree) {
        let Some(i) = choice(tree) else { return };
        let c = &tree.spots[0].moves[i];
        let ms = self.start.elapsed().as_millis().max(1) as u64;
        let score = if is_mate(c.value) {
            let plies = MATE - c.value.abs();
            format!("mate {}", if c.value > 0 { (plies + 1) / 2 } else { -(plies / 2) })
        } else {
            format!("cp {}", c.value)
        };
        let line = principal(tree, c.child);
        let pv: Vec<String> = std::iter::once(c.mv).chain(line.as_slice().iter().copied()).map(|m| m.uci()).collect();
        println!(
            "info depth {} score {score} nodes {} nps {} time {ms} pv {}",
            tree.spots.len().ilog2().max(1),
            self.nodes,
            self.nodes * 1000 / ms,
            pv.join(" ")
        );
    }
}

/// Best answered move, among those that got a fair share of the questions.
pub fn choice(tree: &Tree) -> Option<usize> {
    let s = &tree.spots[0];
    let effort = |c: &Cand| if c.child == NONE { 0 } else { tree.spots[c.child as usize].effort };
    let most = s.moves.iter().map(effort).max()?;
    (0..s.moves.len())
        .filter(|&i| effort(&s.moves[i]) > 0 && effort(&s.moves[i]) as f32 * super::tune(11, 8.0) >= most as f32)
        .max_by_key(|&i| (s.moves[i].value, effort(&s.moves[i])))
}

/// The line the tree expects from a position on, then the local proof at its end.
pub fn principal(tree: &Tree, from: u32) -> Trail {
    let mut moves = Vec::with_capacity(16);
    let mut at = from;
    while at != NONE && moves.len() < super::builder::TRAIL {
        let s = &tree.spots[at as usize];
        let best = s.moves.iter().filter(|c| c.child != NONE).max_by_key(|c| c.value);
        match best {
            Some(c) if c.value >= s.floor => {
                moves.push(c.mv);
                at = c.child;
            }
            _ => {
                if s.moves.is_empty() {
                    moves.extend_from_slice(s.trail.as_slice());
                }
                break;
            }
        }
    }
    let mut t = Trail::EMPTY;
    t.len = moves.len().min(super::builder::TRAIL);
    t.moves[..t.len].copy_from_slice(&moves[..t.len]);
    t
}
