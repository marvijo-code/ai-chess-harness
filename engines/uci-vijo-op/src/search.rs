//! Alpha-beta search: iterative deepening, aspiration windows, principal
//! variation search, and the usual selective tricks around it.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::board::Board;
use crate::eval::{fade, Evaluator};
use crate::history::{piece_to, Context, History, NO_CONT};
use crate::knobs as k;
use crate::movegen::legal_moves;
use crate::picker::Picker;
use crate::reductions::Reductions;
use crate::see::{see_ge, VALUE};
use crate::tt::{Hit, Table, EXACT, LOWER, UPPER};
use crate::types::*;

/// Stack entries kept in front of the root, so "4 plies ago" always exists.
const PAD: usize = 6;

#[derive(Clone, Default)]
pub struct Limits {
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    /// Aim to stop here, and never go past `hard`.
    pub soft: Option<Duration>,
    pub hard: Option<Duration>,
}

pub struct Shared {
    pub table: Table,
    pub stop: AtomicBool,
    /// Nodes of all threads, refreshed in steps.
    pub nodes: AtomicU64,
}

#[derive(Clone, Copy)]
struct Frame {
    /// Corrected static evaluation, NO_SCORE when in check.
    eval: i32,
    /// piece-to of the move played here.
    cont: usize,
    killers: [Move; 2],
    excluded: Move,
    mv: Move,
    fails: u8,
}

const BLANK: Frame =
    Frame { eval: NO_SCORE, cont: NO_CONT, killers: [Move::NONE; 2], excluded: Move::NONE, mv: Move::NONE, fails: 0 };

#[derive(Clone)]
struct Line {
    moves: [Move; MAX_PLY + 1],
    len: usize,
}

#[derive(Clone)]
pub struct Outcome {
    pub best: Move,
    pub ponder: Move,
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
}

pub struct Worker {
    pub eval: Evaluator,
    shared: Arc<Shared>,
    hist: Box<History>,
    reductions: Reductions,
    frames: Vec<Frame>,
    lines: Vec<Line>,
    /// Keys of every position before the current one, game history included.
    keys: Vec<u64>,
    limits: Limits,
    start: Instant,
    nodes: u64,
    reported: u64,
    seldepth: usize,
    root_depth: usize,
    stopped: bool,
    main: bool,
    /// Null move is off below this ply while a null-move result is verified.
    null_from: usize,
    root_nodes: Vec<(Move, u64)>,
}

impl Worker {
    pub fn new(shared: Arc<Shared>, main: bool) -> Worker {
        Worker {
            eval: Evaluator::new(),
            shared,
            hist: History::new(),
            reductions: Reductions::new(),
            frames: vec![BLANK; MAX_PLY + PAD + 4],
            lines: vec![Line { moves: [Move::NONE; MAX_PLY + 1], len: 0 }; MAX_PLY + 4],
            keys: Vec::with_capacity(1024),
            limits: Limits::default(),
            start: Instant::now(),
            nodes: 0,
            reported: 0,
            seldepth: 0,
            root_depth: 0,
            stopped: false,
            main,
            null_from: 0,
            root_nodes: Vec::new(),
        }
    }

    pub fn set_shared(&mut self, shared: Arc<Shared>) {
        self.shared = shared;
    }

    pub fn clear(&mut self) {
        self.hist.clear();
    }

    /// The expected moves after the last search.
    pub fn main_line(&self) -> &[Move] {
        let l = &self.lines[0];
        &l.moves[..l.len]
    }

    /// Searches `root`. `past` holds the keys of the earlier game positions.
    pub fn think(&mut self, root: &Board, past: &[u64], limits: Limits, start: Instant, info: bool) -> Outcome {
        self.limits = limits;
        self.start = start;
        self.nodes = 0;
        self.reported = 0;
        self.stopped = false;
        self.null_from = 0;
        self.keys.clear();
        self.keys.extend_from_slice(past);
        self.frames.fill(BLANK);
        self.eval.reset(root);

        let roots = legal_moves(root);
        let roots = roots.as_slice();
        let mut out = Outcome { best: Move::NONE, ponder: Move::NONE, score: 0, depth: 0, nodes: 0 };
        if roots.is_empty() {
            out.score = if root.in_check() { -MATE } else { 0 };
            return out;
        }
        out.best = roots[0];
        self.root_nodes = roots.iter().map(|&m| (m, 0)).collect();
        let last = self.limits.depth.unwrap_or(MAX_PLY as i32 - 10).clamp(1, MAX_PLY as i32 - 10);
        let mut stable = 0;
        let mut previous = 0;
        for depth in 1..=last {
            self.seldepth = 0;
            self.root_depth = depth as usize;
            self.lines[0].len = 0;
            let score = self.aspirate(root, depth, previous);
            if self.lines[0].len > 0 {
                let best = self.lines[0].moves[0];
                stable = if best == out.best { stable + 1 } else { 0 };
                out.best = best;
                out.ponder = if self.lines[0].len > 1 { self.lines[0].moves[1] } else { Move::NONE };
                if !self.stopped || score.abs() < INF {
                    out.score = score;
                }
            }
            if self.stopped {
                break;
            }
            out.depth = depth;
            if info {
                self.print_info(depth, score);
            }
            if self.main && self.enough(roots.len(), depth, score, previous, stable, out.best) {
                break;
            }
            previous = score;
        }
        out.nodes = self.nodes;
        out
    }

    /// Time control between iterations.
    fn enough(&self, legal: usize, depth: i32, score: i32, previous: i32, stable: i32, best: Move) -> bool {
        let Some(soft) = self.limits.soft else { return false };
        if legal == 1 && depth >= 8 {
            return true;
        }
        let effort = self.root_nodes.iter().find(|r| r.0 == best).map_or(0, |r| r.1) as f64;
        let share = effort / self.nodes.max(1) as f64;
        let mut factor = 1.5 - share * 0.8;
        factor *= [1.5, 1.2, 1.0, 0.9][stable.min(3) as usize];
        factor *= 1.0 + ((previous - score) as f64 / 100.0).clamp(-0.1, 0.5);
        self.start.elapsed().as_secs_f64() > soft.as_secs_f64() * factor
    }

    fn print_info(&self, depth: i32, score: i32) {
        let ms = self.start.elapsed().as_millis().max(1) as u64;
        let nodes = self.nodes.max(self.shared.nodes.load(Relaxed) + self.nodes - self.reported);
        let score = if is_mate(score) {
            let plies = MATE - score.abs();
            format!("mate {}", if score > 0 { (plies + 1) / 2 } else { -(plies / 2) })
        } else {
            format!("cp {score}")
        };
        let line = &self.lines[0];
        let pv: Vec<String> = line.moves[..line.len].iter().map(|m| m.uci()).collect();
        println!(
            "info depth {depth} seldepth {} score {score} nodes {nodes} nps {} hashfull {} time {ms} pv {}",
            self.seldepth,
            nodes * 1000 / ms,
            self.shared.table.fill(),
            pv.join(" ")
        );
    }

    fn aspirate(&mut self, root: &Board, depth: i32, previous: i32) -> i32 {
        if depth < 5 {
            return self.search::<true>(root, -INF, INF, depth, 0, false);
        }
        let mut delta = k::window() + previous.abs().min(2000) / 60;
        let mut alpha = (previous - delta).max(-INF);
        let mut beta = (previous + delta).min(INF);
        let mut lowered = 0;
        loop {
            let score = self.search::<true>(root, alpha, beta, (depth - lowered).max(1), 0, false);
            if self.stopped {
                return if self.lines[0].len > 0 && alpha > -INF { score.clamp(alpha, beta) } else { score };
            }
            if score <= alpha {
                beta = (alpha + beta) / 2;
                alpha = (score - delta).max(-INF);
                lowered = 0;
            } else if score >= beta {
                beta = (score + delta).min(INF);
                lowered = (lowered + 1).min(3);
            } else {
                return score;
            }
            delta += delta / 2 + 4;
            if delta > 900 {
                alpha = -INF;
                beta = INF;
            }
        }
    }

    /// Counts a node and checks the limits. True means: unwind now.
    #[inline(always)]
    fn tick(&mut self) -> bool {
        if self.stopped {
            return true;
        }
        if self.main && self.limits.nodes.is_some_and(|n| self.nodes >= n) {
            self.stopped = true;
            return true;
        }
        if self.nodes - self.reported >= 1024 {
            self.shared.nodes.fetch_add(self.nodes - self.reported, Relaxed);
            self.reported = self.nodes;
            let late = self.main && self.limits.hard.is_some_and(|h| self.start.elapsed() >= h);
            if late || self.shared.stop.load(Relaxed) {
                self.stopped = true;
                return true;
            }
        }
        false
    }

    fn context(&self, b: &Board, ply: usize) -> Context {
        let f = |back: usize| self.frames[ply + PAD - back].cont;
        Context { threats: b.threats(b.us() ^ 1), prev: [f(1), f(2), f(4), f(6)] }
    }

    /// Repetition, 50 moves, or too little material.
    fn is_draw(&self, b: &Board, ply: usize) -> bool {
        if b.halfmove >= 100 && (!b.in_check() || !legal_moves(b).as_slice().is_empty()) {
            return true;
        }
        if b.insufficient_material() {
            return true;
        }
        let reach = (b.halfmove.min(b.since_null) as usize).min(self.keys.len());
        let mut seen = 0;
        let mut back = 4;
        while back <= reach {
            if self.keys[self.keys.len() - back] == b.key {
                // One repeat inside the search is enough; before the root the
                // position must already have stood twice.
                seen += 1;
                if back < ply || seen == 2 {
                    return true;
                }
            }
            back += 2;
        }
        false
    }

    #[inline(always)]
    fn play(&mut self, b: &Board, child: &Board, m: Move, ply: usize) {
        self.shared.table.prefetch(child.key);
        self.eval.push(b, m);
        self.keys.push(b.key);
        self.nodes += 1;
        let f = &mut self.frames[ply + PAD];
        f.mv = m;
        f.cont = if m == Move::NONE { NO_CONT } else { piece_to(b, m) };
    }
    #[inline(always)]
    fn undo(&mut self) {
        self.keys.pop();
        self.eval.pop();
    }

    fn save_line(&mut self, ply: usize, m: Move) {
        let (head, tail) = self.lines.split_at_mut(ply + 1);
        let (own, next) = (&mut head[ply], &tail[0]);
        own.moves[0] = m;
        own.moves[1..=next.len].copy_from_slice(&next.moves[..next.len]);
        own.len = next.len + 1;
    }

    fn search<const PV: bool>(
        &mut self,
        b: &Board,
        mut alpha: i32,
        mut beta: i32,
        mut depth: i32,
        ply: usize,
        cut: bool,
    ) -> i32 {
        let root = ply == 0;
        self.lines[ply].len = 0;
        if depth <= 0 {
            return self.quiesce::<PV>(b, alpha, beta, ply);
        }
        if self.tick() {
            return 0;
        }
        self.seldepth = self.seldepth.max(ply);
        let in_check = b.in_check();
        if !root {
            if self.is_draw(b, ply) {
                return 0;
            }
            if ply >= MAX_PLY - 2 {
                return if in_check { 0 } else { self.eval.evaluate(b) };
            }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let here = ply + PAD;
        let excluded = self.frames[here].excluded;
        let singular_probe = excluded != Move::NONE;
        let hit = if singular_probe { None } else { self.shared.table.probe(b.key, ply) };
        let hash_move = hit.map_or(Move::NONE, |h| h.mv);
        let tt_pv = PV || hit.is_some_and(|h| h.pv);
        if let Some(h) = hit {
            if !PV && h.depth >= depth && h.score != NO_SCORE && b.halfmove < 90 && usable(&h, alpha, beta) {
                if h.score >= beta && hash_move != Move::NONE && !hash_move.is_noisy() {
                    if legal_moves(b).as_slice().contains(&hash_move) {
                        let c = self.context(b, ply);
                        self.hist.update_quiet(b, &c, hash_move, bonus(depth) / 2);
                    }
                }
                return h.score;
            }
        }

        let ctx = self.context(b, ply);
        let mut raw = NO_SCORE;
        let mut eval = NO_SCORE;
        if in_check {
            self.frames[here].eval = NO_SCORE;
        } else if singular_probe {
            eval = self.frames[here].eval;
        } else {
            raw = match hit {
                Some(h) if h.eval != NO_SCORE => h.eval,
                _ => self.eval.evaluate(b),
            };
            let fixed = (fade(b, raw) + self.hist.correction(b, &ctx)).clamp(-MATE_BOUND + 1, MATE_BOUND - 1);
            self.frames[here].eval = fixed;
            eval = fixed;
            match hit {
                // A search result is a better estimate when its bound allows.
                Some(h) if h.score != NO_SCORE && !is_mate(h.score) && usable(&h, eval, eval + 1) => eval = h.score,
                Some(_) => {}
                None => self.shared.table.store(
                    b.key,
                    ply,
                    Hit { mv: Move::NONE, score: NO_SCORE, eval: raw, depth: 0, bound: UPPER, pv: tt_pv },
                ),
            }
        }
        let static_eval = self.frames[here].eval;
        let improving = !in_check && {
            let two = self.frames[here - 2].eval;
            let base = if two != NO_SCORE { two } else { self.frames[here - 4].eval };
            base == NO_SCORE || static_eval > base
        };
        self.frames[here + 1].killers = [Move::NONE; 2];
        self.frames[here + 2].fails = 0;

        if !PV && !in_check && !singular_probe {
            // Far above beta: assume it holds.
            if depth <= 8 && !is_mate(beta) && eval < MATE_BOUND {
                let margin = k::hold_margin() * depth - k::hold_improving() * improving as i32 - 15 * cut as i32;
                if eval - margin.max(20) >= beta {
                    return (eval + beta) / 2;
                }
            }
            // Far below alpha: see if captures can save it.
            if depth <= 4 && eval + k::razor_base() + k::razor_slope() * depth <= alpha {
                let score = self.quiesce::<false>(b, alpha, alpha + 1, ply);
                if score <= alpha || self.stopped {
                    return score;
                }
            }
            // Give the opponent a free move. Still good? Then cut.
            if depth >= 3
                && eval >= beta
                && static_eval >= beta - 18 * depth + k::null_allow()
                && ply >= self.null_from
                && self.frames[here - 1].mv != Move::NONE
                && b.has_pieces(b.us())
                && beta > -MATE_BOUND
            {
                let r = (k::null_base() + k::null_slope() * depth) / 1024 + ((eval - beta) / k::null_gap()).min(3);
                let child = b.make_null();
                self.play(b, &child, Move::NONE, ply);
                let mut score = -self.search::<false>(&child, -beta, -beta + 1, depth - r, ply + 1, !cut);
                self.undo();
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    if is_mate(score) {
                        score = beta;
                    }
                    if self.null_from > 0 || depth < 14 {
                        return score;
                    }
                    self.null_from = ply + 3 * (depth - r).max(0) as usize / 4;
                    let check = self.search::<false>(b, beta - 1, beta, depth - r, ply, false);
                    self.null_from = 0;
                    if check >= beta {
                        return score;
                    }
                }
            }
        }

        // No hash move: this node is not prepared, spend less on it.
        if depth >= 4 && hash_move == Move::NONE && (PV || cut) && !singular_probe {
            depth -= 1;
        }

        // A good capture that beats beta by a margin at low depth will do.
        let high = beta + k::capture_cut() - 50 * improving as i32;
        if !PV
            && !in_check
            && !singular_probe
            && depth >= 5
            && !is_mate(beta)
            && !hit.is_some_and(|h| h.score != NO_SCORE && h.depth >= depth - 3 && h.score < high)
        {
            let mut picker = Picker::noisy(b, &mut self.hist, hash_move);
            while let Some(m) = picker.next() {
                if !see_ge(b, m, high - static_eval) {
                    continue;
                }
                let child = b.make(m);
                self.play(b, &child, m, ply);
                let mut score = -self.quiesce::<false>(&child, -high, -high + 1, ply + 1);
                if score >= high {
                    score = -self.search::<false>(&child, -high, -high + 1, depth - 4, ply + 1, !cut);
                }
                self.undo();
                if self.stopped {
                    return 0;
                }
                if score >= high {
                    let h = Hit { mv: m, score, eval: raw, depth: depth - 3, bound: LOWER, pv: tt_pv };
                    self.shared.table.store(b.key, ply, h);
                    return if is_mate(score) { score } else { score - (high - beta) };
                }
            }
        }

        let killers = self.frames[here].killers;
        let counter = self.hist.counter(ctx.prev[0]);
        let refutations = [killers[0], killers[1], counter];
        let mut picker = Picker::all(b, &mut self.hist, &ctx, hash_move, refutations);
        if picker.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }

        let old_alpha = alpha;
        let mut best = -INF;
        let mut best_move = Move::NONE;
        let mut count = 0;
        let mut skip_quiets = false;
        let mut tried_quiets = Tried::new();
        let mut tried_noisy = Tried::new();

        while let Some(m) = picker.next() {
            if m == excluded {
                continue;
            }
            let noisy = m.is_noisy();
            if skip_quiets && !noisy {
                continue;
            }
            count += 1;
            let history =
                if noisy { self.hist.capture_score(b, m) } else { self.hist.quiet_score(b, &ctx, m) };
            let child = b.make(m);
            let checks = child.in_check();
            let mut r = self.reductions.get(noisy, depth, count);

            if !root && best > -MATE_BOUND && b.has_pieces(b.us()) {
                let near = (depth - r / 1024).max(0);
                if !noisy {
                    if count > (k::count_base() + k::count_slope() * depth * depth) / 1024 / (2 - improving as i32) {
                        skip_quiets = true;
                    }
                    if !checks {
                        if !in_check && near <= 8 && static_eval + k::skip_base() + k::skip_slope() * near + history / k::skip_history() <= alpha {
                            skip_quiets = true;
                            continue;
                        }
                        if near <= 5 && history < -k::history_floor() * depth {
                            continue;
                        }
                    }
                    if near <= 9 && !see_ge(b, m, -k::quiet_loss() * near * near - 20 * checks as i32) {
                        continue;
                    }
                } else if depth <= 9 && !see_ge(b, m, -k::capture_loss() * depth - (history / 64).clamp(-100, 100)) {
                    continue;
                }
            }

            // Is the hash move the only good one? Search it deeper.
            let mut extend = 0;
            if !root && m == hash_move && depth >= 7 && !singular_probe && ply < 2 * self.root_depth {
                let h = hit.unwrap();
                if h.depth >= depth - 3 && h.bound & LOWER != 0 && h.score != NO_SCORE && !is_mate(h.score) {
                    let target = h.score - depth * k::only_margin() * (1 + (tt_pv && !PV) as i32) / 16;
                    self.frames[here].excluded = m;
                    let score = self.search::<false>(b, target - 1, target, (depth - 1) / 2, ply, cut);
                    self.frames[here].excluded = Move::NONE;
                    if self.stopped {
                        return 0;
                    }
                    if score < target {
                        extend = 1;
                        if !PV && score < target - k::only_double() {
                            extend = 2 + (!noisy && score < target - 90) as i32;
                        }
                    } else if target >= beta && !is_mate(target) {
                        return target;
                    } else if h.score >= beta {
                        extend = -2;
                    } else if cut {
                        extend = -1;
                    }
                }
            }

            let before = self.nodes;
            self.play(b, &child, m, ply);
            let next = depth - 1 + extend;
            let mut score;
            if depth >= 2 && count > 1 + root as i32 {
                r += k::late_worse() * !improving as i32 + k::late_cut() * cut as i32;
                r -= k::late_pv() * tt_pv as i32 + 700 * PV as i32 + k::late_check() * checks as i32;
                r -= if noisy { history / 12 } else { history * k::late_history() / 1024 };
                if hash_move.is_noisy() && !noisy {
                    r += k::late_hash_capture();
                }
                if self.frames[here + 1].fails > 2 {
                    r += k::late_fails();
                }
                if m == killers[0] || m == killers[1] || m == counter {
                    r -= k::late_known();
                }
                let reduced = (next - r / 1024).clamp(1.min(next), next + PV as i32);
                score = -self.search::<false>(&child, -alpha - 1, -alpha, reduced, ply + 1, true);
                if score > alpha && reduced < next {
                    let deeper = next + (score > best + k::deeper() + 2 * next) as i32 - (score < best + k::shallower()) as i32;
                    if deeper > reduced {
                        score = -self.search::<false>(&child, -alpha - 1, -alpha, deeper, ply + 1, !cut);
                    }
                    if !noisy {
                        let good = if score > alpha { bonus(depth) } else { -malus(depth) };
                        self.hist.update_cont(&ctx, piece_to(b, m), good);
                    }
                }
            } else if !PV || count > 1 {
                score = -self.search::<false>(&child, -alpha - 1, -alpha, next, ply + 1, !cut);
            } else {
                score = -INF;
            }
            if PV && (count == 1 || score > alpha) {
                score = -self.search::<true>(&child, -beta, -alpha, next, ply + 1, false);
            }
            self.undo();
            if self.stopped {
                return if root { alpha } else { 0 };
            }
            if root {
                let spent = self.nodes - before;
                if let Some(e) = self.root_nodes.iter_mut().find(|e| e.0 == m) {
                    e.1 += spent;
                }
            }

            if score > best {
                best = score;
                if score > alpha {
                    best_move = m;
                    alpha = score;
                    if PV {
                        self.save_line(ply, m);
                    }
                    if score >= beta {
                        break;
                    }
                    // The rest only has to be refuted, so search it lighter.
                    if depth > 4 && depth < 12 && !is_mate(score) {
                        depth -= 1;
                    }
                }
            }
            if m != best_move {
                if noisy {
                    tried_noisy.push(m);
                } else {
                    tried_quiets.push(m);
                }
            }
        }

        if best == -INF {
            // Only the excluded move was legal.
            return alpha;
        }
        if best >= beta {
            self.frames[here].fails += 1;
            self.reward(b, &ctx, best_move, depth + (best > beta + 60) as i32, here, &tried_quiets, &tried_noisy);
        } else if best <= old_alpha && !root && ctx.prev[0] != NO_CONT {
            // All replies failed, so the move that led here was good.
            let m = self.frames[here - 1].mv;
            if !m.is_noisy() {
                let c = Context { threats: 0, prev: [ctx.prev[1], self.frames[here - 3].cont, NO_CONT, NO_CONT] };
                self.hist.update_cont(&c, ctx.prev[0], bonus(depth) / 2);
            }
        }

        if !singular_probe {
            let bound = if best >= beta {
                LOWER
            } else if best_move != Move::NONE {
                EXACT
            } else {
                UPPER
            };
            self.shared.table.store(b.key, ply, Hit { mv: best_move, score: best, eval: raw, depth, bound, pv: tt_pv });
            if !in_check
                && !best_move.is_noisy()
                && !is_mate(best)
                && !(bound == LOWER && best <= static_eval)
                && !(bound == UPPER && best >= static_eval)
            {
                self.hist.update_correction(b, &ctx, best - static_eval, depth);
            }
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn reward(&mut self, b: &Board, c: &Context, m: Move, depth: i32, here: usize, quiets: &Tried, noisy: &Tried) {
        let (up, down) = (bonus(depth), malus(depth));
        if m.is_noisy() {
            self.hist.update_capture(b, m, up);
        } else {
            let f = &mut self.frames[here];
            if f.killers[0] != m {
                f.killers[1] = f.killers[0];
                f.killers[0] = m;
            }
            self.hist.set_counter(c.prev[0], m);
            self.hist.update_quiet(b, c, m, up);
            for &q in quiets.as_slice() {
                self.hist.update_quiet(b, c, q, -down);
            }
        }
        for &q in noisy.as_slice() {
            self.hist.update_capture(b, q, -down);
        }
    }

    /// Plays out captures (and check evasions) until the position is quiet.
    fn quiesce<const PV: bool>(&mut self, b: &Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.lines[ply].len = 0;
        if self.tick() {
            return 0;
        }
        self.seldepth = self.seldepth.max(ply);
        if self.is_draw(b, ply) {
            return 0;
        }
        let in_check = b.in_check();
        if ply >= MAX_PLY - 2 {
            return if in_check { 0 } else { self.eval.evaluate(b) };
        }
        let hit = self.shared.table.probe(b.key, ply);
        let tt_pv = PV || hit.is_some_and(|h| h.pv);
        if let Some(h) = hit {
            if !PV && h.score != NO_SCORE && b.halfmove < 90 && usable(&h, alpha, beta) {
                return h.score;
            }
        }
        let hash_move = hit.map_or(Move::NONE, |h| h.mv);
        let ctx = self.context(b, ply);
        let mut raw = NO_SCORE;
        let mut best = -MATE + ply as i32;
        let mut floor = -INF;
        if !in_check {
            raw = match hit {
                Some(h) if h.eval != NO_SCORE => h.eval,
                _ => self.eval.evaluate(b),
            };
            best = (fade(b, raw) + self.hist.correction(b, &ctx)).clamp(-MATE_BOUND + 1, MATE_BOUND - 1);
            self.frames[ply + PAD].eval = best;
            if let Some(h) = hit {
                if h.score != NO_SCORE && !is_mate(h.score) && usable(&h, best, best + 1) {
                    best = h.score;
                }
            }
            if best >= beta {
                if hit.is_none() {
                    let h = Hit { mv: Move::NONE, score: best, eval: raw, depth: 0, bound: LOWER, pv: false };
                    self.shared.table.store(b.key, ply, h);
                }
                return if is_mate(best) { best } else { (best + beta) / 2 };
            }
            alpha = alpha.max(best);
            floor = best + k::quiet_floor();
        }

        let mut picker = if in_check {
            Picker::all(b, &mut self.hist, &ctx, hash_move, [Move::NONE; 3])
        } else {
            Picker::noisy(b, &mut self.hist, hash_move)
        };
        let mut best_move = Move::NONE;
        let mut count = 0;
        while let Some(m) = picker.next() {
            count += 1;
            if best > -MATE_BOUND {
                if in_check {
                    // One quiet evasion has been tried; the rest rarely helps.
                    if count > 2 && !m.is_noisy() {
                        break;
                    }
                } else {
                    if picker.in_bad_noisy() {
                        break;
                    }
                    if !m.is_promotion() {
                        let gain = floor + VALUE[b.captured_kind(m)];
                        if gain <= alpha || (floor <= alpha && !see_ge(b, m, 1)) {
                            best = best.max(gain.min(floor).min(alpha));
                            continue;
                        }
                    }
                }
            }
            let child = b.make(m);
            self.play(b, &child, m, ply);
            let score = -self.quiesce::<PV>(&child, -beta, -alpha, ply + 1);
            self.undo();
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    best_move = m;
                    alpha = score;
                    if PV {
                        self.save_line(ply, m);
                    }
                    if score >= beta {
                        break;
                    }
                }
            }
        }
        let bound = if best >= beta { LOWER } else { UPPER };
        self.shared.table.store(b.key, ply, Hit { mv: best_move, score: best, eval: raw, depth: 0, bound, pv: tt_pv });
        best
    }
}

/// Can this stored score stand in for a search with the given window?
#[inline(always)]
fn usable(h: &Hit, alpha: i32, beta: i32) -> bool {
    match h.bound {
        EXACT => true,
        LOWER => h.score >= beta,
        _ => h.score <= alpha,
    }
}

fn bonus(depth: i32) -> i32 {
    (k::reward_slope() * depth - 80).clamp(0, k::reward_top())
}
fn malus(depth: i32) -> i32 {
    (k::blame_slope() * depth - 90).clamp(0, k::blame_top())
}

/// Moves already searched at a node, for the history penalty.
struct Tried {
    moves: [Move; 32],
    len: usize,
}
impl Tried {
    fn new() -> Tried {
        Tried { moves: [Move::NONE; 32], len: 0 }
    }
    #[inline(always)]
    fn push(&mut self, m: Move) {
        if self.len < 32 {
            self.moves[self.len] = m;
            self.len += 1;
        }
    }
    fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}
