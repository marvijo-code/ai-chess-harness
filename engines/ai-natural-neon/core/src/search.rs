use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::bitboard::rel_rank;
use crate::board::Board;
use crate::eval::{analyze_position, evaluate_fast, game_phase, EvalSummary, PawnTable};
use crate::movegen::{generate_legal_moves, generate_legal_quiets, generate_qsearch_moves};
use crate::tt::{TranspositionTable, EVAL_NONE, TT_EXACT, TT_LOWER, TT_UPPER};
use crate::types::{Color, Move, PieceType, INF, MATE_BOUND, MATE_SCORE, MAX_PLY};

const MVV_VAL: [i32; 6] = [100, 320, 330, 500, 900, 10000];
const CONT_SIZE: usize = 6 * 64 * 6 * 64;
const CAP_HIST_SIZE: usize = 2 * 6 * 64 * 6;
const CORR_SIZE: usize = 16384;
const CORR_MASK: usize = CORR_SIZE - 1;
const CORR_SCALE: i32 = 256;
const CORR_MAX: i32 = 180 * CORR_SCALE;

pub struct SearchState {
    pub pawn_table: PawnTable,
    pub history: [[[i32; 64]; 64]; 2],
    pub countermoves: [[[Move; 64]; 64]; 2],
    pub cont1: Vec<i16>,
    pub cont2: Vec<i16>,
    pub cap_hist: Vec<i32>,
    pub pawn_corr: Vec<i32>,
    pub non_pawn_corr: Vec<i32>,
}

impl SearchState {
    pub fn new() -> Self {
        Self {
            pawn_table: PawnTable::new(),
            history: [[[0; 64]; 64]; 2],
            countermoves: [[[Move::NONE; 64]; 64]; 2],
            cont1: vec![0i16; CONT_SIZE],
            cont2: vec![0i16; CONT_SIZE],
            cap_hist: vec![0i32; CAP_HIST_SIZE],
            pawn_corr: vec![0i32; 2 * CORR_SIZE],
            non_pawn_corr: vec![0i32; 4 * CORR_SIZE],
        }
    }

    pub fn clear(&mut self) {
        self.pawn_table.clear();
        self.history = [[[0; 64]; 64]; 2];
        self.countermoves = [[[Move::NONE; 64]; 64]; 2];
        self.cont1.fill(0);
        self.cont2.fill(0);
        self.cap_hist.fill(0);
        self.pawn_corr.fill(0);
        self.non_pawn_corr.fill(0);
    }

    pub fn age(&mut self) {
        for c in 0..2 {
            for f in 0..64 {
                for t in 0..64 {
                    self.history[c][f][t] >>= 1;
                }
            }
        }
        for v in &mut self.cont1 {
            *v >>= 1;
        }
        for v in &mut self.cont2 {
            *v >>= 1;
        }
        for v in &mut self.cap_hist {
            *v >>= 1;
        }
        for v in &mut self.pawn_corr {
            *v = (*v * 3) / 4;
        }
        for v in &mut self.non_pawn_corr {
            *v = (*v * 3) / 4;
        }
    }
}

impl Default for SearchState {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn cont_idx(prev_pt: PieceType, prev_to: u8, pt: PieceType, to: u8) -> usize {
    (((prev_pt.idx() * 64 + prev_to as usize) * 6 + pt.idx()) * 64) + to as usize
}

#[inline(always)]
fn cap_hist_idx(side: usize, pt: PieceType, to: u8, cap_pt: PieceType) -> usize {
    (((side * 6 + pt.idx()) * 64 + to as usize) * 6) + cap_pt.idx()
}

#[inline(always)]
fn update_butterfly_hist(slot: &mut i32, bonus: i32) {
    let clamped = bonus.clamp(-400, 400);
    *slot += clamped - (*slot * clamped.abs()) / 16384;
}

#[inline(always)]
fn update_cont_hist(slot: &mut i16, bonus: i32) {
    let cur = *slot as i32;
    let clamped = bonus.clamp(-400, 400);
    let next = cur + clamped - (cur * clamped.abs()) / 16384;
    *slot = next.clamp(-16384, 16384) as i16;
}

#[inline(always)]
fn update_cap_hist(slot: &mut i32, bonus: i32) {
    let clamped = bonus.clamp(-400, 400);
    *slot += clamped - (*slot * clamped.abs()) / 16384;
}

#[inline(always)]
fn update_corr_slot(slot: &mut i32, diff_cp: i32, weight: i32) {
    let target = diff_cp.clamp(-200, 200) * CORR_SCALE;
    let next = (*slot * (256 - weight) + target * weight) / 256;
    *slot = next.clamp(-CORR_MAX, CORR_MAX);
}

#[derive(Clone)]
pub struct SearchLimits {
    pub movetime_ms: Option<u64>,
    pub wtime_ms: Option<u64>,
    pub btime_ms: Option<u64>,
    pub winc_ms: Option<u64>,
    pub binc_ms: Option<u64>,
    pub max_depth: i32,
    pub max_nodes: Option<u64>,
    pub infinite: bool,
    pub threads: usize,
    pub avoid_moves: Vec<String>,
    pub strict_avoid: bool,
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            movetime_ms: Some(3000),
            wtime_ms: None,
            btime_ms: None,
            winc_ms: None,
            binc_ms: None,
            max_depth: 64,
            max_nodes: None,
            infinite: false,
            threads: 1,
            avoid_moves: Vec::new(),
            strict_avoid: false,
        }
    }
}

#[derive(Clone)]
pub struct CandidateInfo {
    pub uci: String,
    pub bucket: &'static str,
    pub score_cp: i32,
    pub is_mate: Option<i32>,
    pub pv: Vec<String>,
    pub verdict: String,
}

pub struct SearchResult {
    pub best_move: Move,
    pub score_cp: i32,
    pub is_mate: Option<i32>,
    pub depth: i32,
    pub nodes: u64,
    pub summary: EvalSummary,
    pub opponent_threat: String,
    pub candidates: Vec<CandidateInfo>,
    pub comment: String,
}

#[inline(always)]
fn compute_contempt(adv: i32) -> i32 {
    if adv >= MATE_BOUND {
        -200
    } else if adv <= -MATE_BOUND {
        160
    } else if adv >= 120 {
        -(120 + ((adv - 120) / 5).min(80))
    } else if adv >= 50 {
        -(20 + ((adv - 50) * 40 / 70)).clamp(20, 60)
    } else if adv <= -120 {
        80 + ((-adv - 120) / 6).min(80)
    } else {
        0
    }
}

#[derive(Copy, Clone)]
enum MoveStep {
    Continue,
    Cutoff(i32),
    DirectReturn(i32),
}

struct Searcher<'a> {
    board: &'a mut Board,
    tt: &'a TranspositionTable,
    state: &'a mut SearchState,
    global_stop: &'a AtomicBool,
    local_stop: &'a AtomicBool,
    shared_nodes: &'a AtomicU64,
    soft_deadline: Instant,
    hard_deadline: Instant,
    max_nodes: u64,
    nodes: u64,
    unflushed_nodes: u64,
    seldepth: usize,
    aborted: bool,
    is_main: bool,
    root_history_len: usize,
    root_side: Color,
    root_depth: i32,
    root_phase: i32,
    contempt: i32,
    killers: [[Move; 2]; MAX_PLY],
    eval_stack: [i32; MAX_PLY],
    move_stack: [(Move, PieceType); MAX_PLY],
    pv_table: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
    lmr_table: [[i32; 64]; 64],
    avoid_set: Vec<Move>,
    strict_avoid: bool,
}

impl<'a> Searcher<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        board: &'a mut Board,
        tt: &'a TranspositionTable,
        state: &'a mut SearchState,
        global_stop: &'a AtomicBool,
        local_stop: &'a AtomicBool,
        shared_nodes: &'a AtomicU64,
        soft_ms: u64,
        hard_ms: u64,
        max_nodes: u64,
        is_main: bool,
        avoid_moves: &[String],
        strict_avoid: bool,
    ) -> Self {
        let mut lmr_table = [[0i32; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                let r = 0.70 + (d as f64).ln() * (m as f64).ln() / 2.20;
                lmr_table[d][m] = r as i32;
            }
        }
        let mut avoid_set = Vec::new();
        if !avoid_moves.is_empty() {
            let legal = generate_legal_moves(board, false);
            for &mv in legal.as_slice() {
                let u = mv.to_uci();
                if avoid_moves.iter().any(|a| a == &u) {
                    avoid_set.push(mv);
                }
            }
        }
        let now = Instant::now();
        let root_history_len = board.history.len();
        let root_side = board.side;
        let root_phase = game_phase(board);
        let root_eval = evaluate_fast(board, &mut state.pawn_table);
        let contempt = compute_contempt(root_eval);
        Self {
            board,
            tt,
            state,
            global_stop,
            local_stop,
            shared_nodes,
            soft_deadline: now + Duration::from_millis(soft_ms),
            hard_deadline: now + Duration::from_millis(hard_ms),
            max_nodes,
            nodes: 0,
            unflushed_nodes: 0,
            seldepth: 0,
            aborted: false,
            is_main,
            root_history_len,
            root_side,
            root_depth: 1,
            root_phase,
            contempt,
            killers: [[Move::NONE; 2]; MAX_PLY],
            eval_stack: [-INF; MAX_PLY],
            move_stack: [(Move::NONE, PieceType::Pawn); MAX_PLY],
            pv_table: [[Move::NONE; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            lmr_table,
            avoid_set,
            strict_avoid,
        }
    }

    #[inline(always)]
    fn bump_node(&mut self) {
        self.nodes += 1;
        self.unflushed_nodes += 1;
        if self.unflushed_nodes >= 1024 {
            self.shared_nodes
                .fetch_add(self.unflushed_nodes, Ordering::Relaxed);
            self.unflushed_nodes = 0;
        }
    }

    fn flush_nodes(&mut self) {
        if self.unflushed_nodes > 0 {
            self.shared_nodes
                .fetch_add(self.unflushed_nodes, Ordering::Relaxed);
            self.unflushed_nodes = 0;
        }
    }

    #[inline(always)]
    fn check_limits(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if self.is_main && self.nodes >= self.max_nodes {
            self.aborted = true;
            return true;
        }
        if (self.nodes & 4095) == 0 {
            if self.global_stop.load(Ordering::Relaxed)
                || self.local_stop.load(Ordering::Relaxed)
                || Instant::now() >= self.hard_deadline
            {
                self.aborted = true;
                return true;
            }
            if self.max_nodes < u64::MAX
                && self.shared_nodes.load(Ordering::Relaxed) >= self.max_nodes
            {
                self.aborted = true;
                return true;
            }
        }
        false
    }

    #[inline(always)]
    fn draw_score(&self) -> i32 {
        if self.board.side == self.root_side {
            self.contempt
        } else {
            -self.contempt
        }
    }

    #[inline(always)]
    fn correction_value(&self) -> i32 {
        let s = self.board.side.idx();
        let pc = self.state.pawn_corr[s * CORR_SIZE + ((self.board.pawn_hash as usize) & CORR_MASK)];
        let npc_w = self.state.non_pawn_corr
            [(s * 2) * CORR_SIZE + ((self.board.non_pawn_hash[0] as usize) & CORR_MASK)];
        let npc_b = self.state.non_pawn_corr
            [(s * 2 + 1) * CORR_SIZE + ((self.board.non_pawn_hash[1] as usize) & CORR_MASK)];
        ((pc + npc_w + npc_b) / CORR_SCALE).clamp(-180, 180)
    }

    #[inline(always)]
    fn update_correction(&mut self, diff_cp: i32, depth: i32) {
        let s = self.board.side.idx();
        let weight = (depth + 1).min(16);
        let p_idx = s * CORR_SIZE + ((self.board.pawn_hash as usize) & CORR_MASK);
        update_corr_slot(&mut self.state.pawn_corr[p_idx], diff_cp, weight);
        let nw_idx = (s * 2) * CORR_SIZE + ((self.board.non_pawn_hash[0] as usize) & CORR_MASK);
        update_corr_slot(&mut self.state.non_pawn_corr[nw_idx], diff_cp, weight);
        let nb_idx =
            (s * 2 + 1) * CORR_SIZE + ((self.board.non_pawn_hash[1] as usize) & CORR_MASK);
        update_corr_slot(&mut self.state.non_pawn_corr[nb_idx], diff_cp, weight);
    }

    #[inline(always)]
    fn quiet_history(&self, mv: Move, pt: PieceType, ply: usize) -> i32 {
        let from = mv.from_sq() as usize;
        let to = mv.to_sq() as usize;
        let mut h = self.state.history[self.board.side.idx()][from][to];
        if ply >= 1 {
            let (pm1, pt1) = self.move_stack[ply - 1];
            if !pm1.is_none() {
                h += self.state.cont1[cont_idx(pt1, pm1.to_sq(), pt, mv.to_sq())] as i32;
            }
        }
        if ply >= 2 {
            let (pm2, pt2) = self.move_stack[ply - 2];
            if !pm2.is_none() {
                h += self.state.cont2[cont_idx(pt2, pm2.to_sq(), pt, mv.to_sq())] as i32;
            }
        }
        h
    }

    #[inline(always)]
    fn score_capture(&self, mv: Move) -> i32 {
        let to = mv.to_sq() as usize;
        let from = mv.from_sq() as usize;
        let mut s = 0i32;
        if let Some(promo) = mv.promo_piece() {
            s += match promo {
                PieceType::Queen => 900_000,
                PieceType::Knight => 650_000,
                PieceType::Rook => 400_000,
                _ => 300_000,
            };
        }
        let cap_pt = if mv.is_ep() {
            PieceType::Pawn
        } else if let Some((_, pt)) = self.board.mailbox[to] {
            pt
        } else {
            return s;
        };
        let moving_pt = self.board.mailbox[from]
            .map(|(_, pt)| pt)
            .unwrap_or(PieceType::Pawn);
        let ch = self.state.cap_hist
            [cap_hist_idx(self.board.side.idx(), moving_pt, mv.to_sq(), cap_pt)];
        s + MVV_VAL[cap_pt.idx()] * 16 - MVV_VAL[moving_pt.idx()] + ch
    }

    fn move_score(&self, mv: Move, tt_move: Move, ply: usize, prev_move: Move) -> i32 {
        if mv == tt_move {
            return 1_000_000;
        }
        let to = mv.to_sq() as usize;
        let from = mv.from_sq() as usize;
        if let Some(promo) = mv.promo_piece() {
            if promo == PieceType::Queen {
                return 920_000;
            }
            if promo == PieceType::Knight {
                return 650_000;
            }
        }
        let is_cap = self.board.mailbox[to].is_some() || mv.is_ep();
        if is_cap {
            let see = self.board.see(mv);
            let base = self.score_capture(mv);
            if see >= 0 {
                return 800_000 + base + see;
            }
            return 100_000 + see + (base / 16);
        }
        if mv == self.killers[ply][0] {
            return 700_000;
        }
        if mv == self.killers[ply][1] {
            return 690_000;
        }
        let side_idx = self.board.side.idx();
        if !prev_move.is_none()
            && mv
                == self.state.countermoves[side_idx][prev_move.from_sq() as usize]
                    [prev_move.to_sq() as usize]
        {
            return 680_000;
        }
        let pt = self.board.mailbox[from]
            .map(|(_, p)| p)
            .unwrap_or(PieceType::Pawn);
        let mut s = 200_000 + self.quiet_history(mv, pt, ply).clamp(-50_000, 50_000);

        if ply == 0 && self.root_phase >= 16 {
            let rights_mask = if side_idx == 0 { 3 } else { 12 };
            if (self.board.castling & rights_mask) != 0
                && (pt == PieceType::Knight || pt == PieceType::Bishop)
                && rel_rank(self.board.side, mv.from_sq()) > 0
                && !self.board.is_square_attacked(mv.from_sq(), self.board.side.flip())
                && !self.board.gives_check(mv)
            {
                let home_rank = if side_idx == 0 {
                    crate::bitboard::RANK_1
                } else {
                    crate::bitboard::RANK_8
                };
                let minors = self.board.pieces[side_idx][1] | self.board.pieces[side_idx][2];
                if (minors & home_rank) != 0 {
                    s -= 14_000;
                }
            }
        }
        s
    }

    fn qsearch(&mut self, ply: usize, mut alpha: i32, beta: i32, qply: usize) -> i32 {
        if self.check_limits() {
            return 0;
        }
        self.bump_node();
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        if ply >= MAX_PLY - 1 {
            return evaluate_fast(self.board, &mut self.state.pawn_table);
        }

        let pv_node = beta - alpha > 1;
        let in_check = self.board.in_check();

        let mut tt_move = Move::NONE;
        let mut tt_eval = EVAL_NONE;
        if qply <= 1 {
            if let Some((tm, ts, te, _td, tb)) = self.tt.probe(self.board.hash, ply) {
                tt_move = tm;
                tt_eval = te;
                if !pv_node {
                    match tb {
                        TT_EXACT => return ts,
                        TT_LOWER if ts >= beta => return ts,
                        TT_UPPER if ts <= alpha => return ts,
                        _ => {}
                    }
                }
            }
        }

        let orig_alpha = alpha;
        let mut stand_pat = 0;
        let mut raw_eval = EVAL_NONE;
        if !in_check {
            let raw = if tt_eval != EVAL_NONE {
                tt_eval as i32
            } else {
                evaluate_fast(self.board, &mut self.state.pawn_table)
            };
            raw_eval = raw.clamp(-30000, 30000) as i16;
            stand_pat = (raw + self.correction_value()).clamp(-MATE_BOUND + 1, MATE_BOUND - 1);
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        let moves = generate_qsearch_moves(self.board, qply == 0);
        if moves.len == 0 {
            return if in_check {
                -MATE_SCORE + ply as i32
            } else {
                stand_pat
            };
        }

        let mut scored: [(i32, Move); 256] = [(0, Move::NONE); 256];
        for i in 0..moves.len {
            let mv = moves.moves[i];
            let s = if mv == tt_move {
                2_000_000
            } else {
                let to = mv.to_sq() as usize;
                let from = mv.from_sq() as usize;
                let mut sc = 0i32;
                if let Some(promo) = mv.promo_piece() {
                    sc += if promo == PieceType::Queen {
                        50_000
                    } else {
                        20_000
                    };
                }
                if mv.is_ep() {
                    sc += 1050;
                } else if let Some((_, cap_pt)) = self.board.mailbox[to] {
                    let att_pt = self.board.mailbox[from]
                        .map(|(_, p)| p)
                        .unwrap_or(PieceType::Pawn);
                    sc += MVV_VAL[cap_pt.idx()] * 10 - MVV_VAL[att_pt.idx()];
                } else {
                    sc += 500;
                }
                sc
            };
            scored[i] = (s, mv);
        }

        let mut best_score = if in_check { -INF } else { stand_pat };
        let mut best_move = Move::NONE;

        for i in 0..moves.len {
            // Incremental selection pick
            let mut best_i = i;
            let mut best_s = scored[i].0;
            for j in (i + 1)..moves.len {
                if scored[j].0 > best_s {
                    best_s = scored[j].0;
                    best_i = j;
                }
            }
            if best_i != i {
                scored.swap(i, best_i);
            }

            let mv = scored[i].1;
            let to = mv.to_sq() as usize;
            let is_cap = self.board.mailbox[to].is_some() || mv.is_ep();
            let is_promo = mv.promo_raw() != 0;

            if !in_check && !is_promo && is_cap {
                let victim_val = if mv.is_ep() {
                    100
                } else {
                    self.board.mailbox[to]
                        .map(|(_, pt)| MVV_VAL[pt.idx()])
                        .unwrap_or(0)
                };
                if stand_pat + victim_val + 160 < alpha {
                    continue;
                }
                if self.board.see(mv) < 0 {
                    continue;
                }
            } else if !in_check && !is_cap && !is_promo && self.board.see(mv) < -20 {
                continue;
            }

            self.board.make_move(mv);
            let score = -self.qsearch(ply + 1, -beta, -alpha, qply + 1);
            self.board.unmake_move();
            if self.aborted {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        if qply <= 1 {
                            self.tt.store(
                                self.board.hash,
                                mv,
                                best_score,
                                raw_eval,
                                0,
                                TT_LOWER,
                                ply,
                            );
                        }
                        return beta;
                    }
                }
            }
        }

        let bound = if best_score > orig_alpha {
            TT_EXACT
        } else {
            TT_UPPER
        };
        if qply <= 1 && (!best_move.is_none() || !in_check) {
            self.tt.store(
                self.board.hash,
                best_move,
                best_score,
                raw_eval,
                0,
                bound,
                ply,
            );
        }
        best_score
    }

    #[allow(clippy::too_many_arguments)]
    fn try_move_in_ab(
        &mut self,
        mv: Move,
        depth: i32,
        ply: usize,
        alpha: &mut i32,
        beta: i32,
        pv_node: bool,
        in_check: bool,
        improving: bool,
        static_eval: i32,
        tt_move: Move,
        tt_hit: bool,
        tt_depth: i16,
        tt_bound: u8,
        tt_score: i32,
        prev_move: Move,
        excluded_move: Move,
        countermove: Move,
        double_exts: i32,
        legal_played: &mut usize,
        best_score: &mut i32,
        best_move: &mut Move,
        quiet_tried: &mut [Move; 64],
        quiet_pts: &mut [PieceType; 64],
        quiet_count: &mut usize,
        caps_tried: &mut [(Move, PieceType, PieceType); 32],
        caps_count: &mut usize,
    ) -> MoveStep {
        let to = mv.to_sq() as usize;
        let from = mv.from_sq() as usize;
        let captured_pt = if mv.is_ep() {
            Some(PieceType::Pawn)
        } else {
            self.board.mailbox[to].map(|(_, p)| p)
        };
        let is_cap = captured_pt.is_some();
        let is_promo = mv.promo_raw() != 0;
        let is_tactical = is_cap || is_promo;
        let moving_pt = self.board.mailbox[from]
            .map(|(_, p)| p)
            .unwrap_or(PieceType::Pawn);

        let is_pawn_7th =
            moving_pt == PieceType::Pawn && rel_rank(self.board.side, mv.to_sq()) == 6;
        let gives_check = self.board.gives_check(mv);

        if ply > 0 && !pv_node && !in_check && *legal_played > 0 && !gives_check && !is_pawn_7th {
            // Late Move Pruning (LMP) modulated by `improving`
            if !is_tactical && depth <= 4 {
                let lmp_limit = if improving {
                    4 + depth * depth
                } else {
                    (4 + depth * depth) / 2
                } as usize;
                if *quiet_count >= lmp_limit {
                    return MoveStep::Continue;
                }
            }

            // Quiet History Pruning at low depth
            if !is_tactical && depth <= 3 {
                let qh = self.quiet_history(mv, moving_pt, ply);
                if qh < -2000 * depth {
                    return MoveStep::Continue;
                }
            }

            // Futility pruning modulated by `improving`
            if !is_tactical && depth <= 4 && alpha.abs() < MATE_BOUND {
                let fut_margin = 95 * depth + if improving { 45 } else { 0 };
                if static_eval + fut_margin <= *alpha {
                    return MoveStep::Continue;
                }
            }

            // SEE pruning at shallow depths
            if depth <= 6 && (is_tactical || depth <= 4) {
                let see_thresh = if is_tactical { -100 * depth } else { -70 * depth };
                if self.board.see(mv) < see_thresh {
                    return MoveStep::Continue;
                }
            }
        }

        // Extensions: Singular + Double extension, or passed-pawn-to-7th extension
        let mut ext = 0i32;
        let mut next_double_exts = double_exts;
        if ply > 0
            && !in_check
            && depth >= 7
            && mv == tt_move
            && excluded_move.is_none()
            && tt_hit
            && tt_depth >= (depth - 3) as i16
            && (tt_bound == TT_LOWER || tt_bound == TT_EXACT)
            && tt_score.abs() < MATE_BOUND
            && ply < (self.root_depth * 2).max(16) as usize
        {
            let singular_beta = tt_score - 2 * depth;
            let singular_depth = (depth - 1) / 2;
            let se_score = self.alpha_beta(
                singular_depth,
                ply,
                singular_beta - 1,
                singular_beta,
                false,
                prev_move,
                mv,
                double_exts,
            );
            if self.aborted {
                return MoveStep::DirectReturn(0);
            }
            if se_score < singular_beta {
                ext = 1;
                if !pv_node && se_score < singular_beta - 50 && double_exts < 6 {
                    ext = 2;
                    next_double_exts += 1;
                }
            } else if singular_beta >= beta {
                return MoveStep::DirectReturn(singular_beta);
            }
        } else if is_pawn_7th && ply < 24 {
            ext = 1;
        }

        if !is_tactical && *quiet_count < 64 {
            quiet_tried[*quiet_count] = mv;
            quiet_pts[*quiet_count] = moving_pt;
            *quiet_count += 1;
        } else if let Some(cap_pt) = captured_pt {
            if *caps_count < 32 {
                caps_tried[*caps_count] = (mv, moving_pt, cap_pt);
                *caps_count += 1;
            }
        }

        self.move_stack[ply] = (mv, moving_pt);
        self.board.make_move(mv);
        let new_depth = depth - 1 + ext;

        let mut score;
        if *legal_played == 0 {
            score = -self.alpha_beta(
                new_depth,
                ply + 1,
                -beta,
                -*alpha,
                true,
                mv,
                Move::NONE,
                next_double_exts,
            );
        } else {
            let mut r = 0;
            if depth >= 3
                && *legal_played >= 3
                && !is_tactical
                && !in_check
                && !gives_check
                && !is_pawn_7th
                && ext == 0
            {
                r = self.lmr_table[depth.min(63) as usize][(*legal_played).min(63)];
                if pv_node {
                    r -= 1;
                }
                if improving {
                    r -= 1;
                } else {
                    r += 1;
                }
                if mv == self.killers[ply][0]
                    || mv == self.killers[ply][1]
                    || mv == countermove
                {
                    r -= 1;
                }
                let hist = self.quiet_history(mv, moving_pt, ply);
                r -= (hist / 6000).clamp(-2, 2);
                r = r.clamp(0, (new_depth - 1).max(0));
            }

            score = -self.alpha_beta(
                new_depth - r,
                ply + 1,
                -*alpha - 1,
                -*alpha,
                true,
                mv,
                Move::NONE,
                next_double_exts,
            );
            if score > *alpha && r > 0 && !self.aborted {
                score = -self.alpha_beta(
                    new_depth,
                    ply + 1,
                    -*alpha - 1,
                    -*alpha,
                    true,
                    mv,
                    Move::NONE,
                    next_double_exts,
                );
            }
            if score > *alpha && score < beta && !self.aborted {
                score = -self.alpha_beta(
                    new_depth,
                    ply + 1,
                    -beta,
                    -*alpha,
                    true,
                    mv,
                    Move::NONE,
                    next_double_exts,
                );
            }
        }
        self.board.unmake_move();
        *legal_played += 1;

        if self.aborted {
            return MoveStep::DirectReturn(0);
        }

        if score > *best_score {
            *best_score = score;
            *best_move = mv;

            if score > *alpha {
                *alpha = score;
                if excluded_move.is_none() {
                    self.pv_table[ply][0] = mv;
                    let child_len = self.pv_len[ply + 1].min(MAX_PLY - 1);
                    for j in 0..child_len {
                        self.pv_table[ply][j + 1] = self.pv_table[ply + 1][j];
                    }
                    self.pv_len[ply] = child_len + 1;
                }

                if *alpha >= beta {
                    let side_idx = self.board.side.idx();
                    let bonus = (depth * depth * 12).min(400);
                    if !is_tactical {
                        if self.killers[ply][0] != mv {
                            self.killers[ply][1] = self.killers[ply][0];
                            self.killers[ply][0] = mv;
                        }
                        if !prev_move.is_none() {
                            self.state.countermoves[side_idx][prev_move.from_sq() as usize]
                                [prev_move.to_sq() as usize] = mv;
                        }
                        update_butterfly_hist(&mut self.state.history[side_idx][from][to], bonus);

                        let p1 = if ply >= 1 && !self.move_stack[ply - 1].0.is_none() {
                            Some(self.move_stack[ply - 1])
                        } else {
                            None
                        };
                        let p2 = if ply >= 2 && !self.move_stack[ply - 2].0.is_none() {
                            Some(self.move_stack[ply - 2])
                        } else {
                            None
                        };
                        if let Some((pm1, pt1)) = p1 {
                            let ci = cont_idx(pt1, pm1.to_sq(), moving_pt, mv.to_sq());
                            update_cont_hist(&mut self.state.cont1[ci], bonus);
                        }
                        if let Some((pm2, pt2)) = p2 {
                            let ci = cont_idx(pt2, pm2.to_sq(), moving_pt, mv.to_sq());
                            update_cont_hist(&mut self.state.cont2[ci], bonus);
                        }

                        for q_i in 0..*quiet_count {
                            let qm = quiet_tried[q_i];
                            if qm != mv {
                                let qpt = quiet_pts[q_i];
                                let qf = qm.from_sq() as usize;
                                let qt = qm.to_sq() as usize;
                                update_butterfly_hist(
                                    &mut self.state.history[side_idx][qf][qt],
                                    -bonus,
                                );
                                if let Some((pm1, pt1)) = p1 {
                                    let ci = cont_idx(pt1, pm1.to_sq(), qpt, qm.to_sq());
                                    update_cont_hist(&mut self.state.cont1[ci], -bonus);
                                }
                                if let Some((pm2, pt2)) = p2 {
                                    let ci = cont_idx(pt2, pm2.to_sq(), qpt, qm.to_sq());
                                    update_cont_hist(&mut self.state.cont2[ci], -bonus);
                                }
                            }
                        }
                    } else if let Some(cap_pt) = captured_pt {
                        let cidx = cap_hist_idx(side_idx, moving_pt, mv.to_sq(), cap_pt);
                        update_cap_hist(&mut self.state.cap_hist[cidx], bonus);
                        for c_i in 0..*caps_count {
                            let (cm, cm_pt, c_cap_pt) = caps_tried[c_i];
                            if cm != mv {
                                let ci = cap_hist_idx(side_idx, cm_pt, cm.to_sq(), c_cap_pt);
                                update_cap_hist(&mut self.state.cap_hist[ci], -bonus);
                            }
                        }
                    }
                    return MoveStep::Cutoff(beta);
                }
            }
        }
        MoveStep::Continue
    }

    #[allow(clippy::too_many_arguments)]
    fn alpha_beta(
        &mut self,
        mut depth: i32,
        ply: usize,
        mut alpha: i32,
        mut beta: i32,
        allow_null: bool,
        prev_move: Move,
        excluded_move: Move,
        double_exts: i32,
    ) -> i32 {
        if self.check_limits() {
            return 0;
        }
        self.pv_len[ply] = 0;

        if ply >= MAX_PLY - 1 {
            return evaluate_fast(self.board, &mut self.state.pawn_table);
        }
        if ply > 0 {
            if self.board.halfmove >= 100
                || self.board.is_repetition(self.root_history_len)
                || self.board.is_insufficient_material()
            {
                return self.draw_score();
            }
            alpha = alpha.max(-MATE_SCORE + ply as i32);
            beta = beta.min(MATE_SCORE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let in_check = self.board.in_check();
        if in_check && depth < MAX_PLY as i32 - 2 {
            depth += 1;
        }
        if depth <= 0 {
            return self.qsearch(ply, alpha, beta, 0);
        }

        self.bump_node();
        if ply > self.seldepth {
            self.seldepth = ply;
        }

        let pv_node = beta - alpha > 1;
        let mut tt_move = Move::NONE;
        let mut tt_score = 0i32;
        let mut tt_eval = EVAL_NONE;
        let mut tt_depth = 0i16;
        let mut tt_bound = TT_UPPER;
        let mut tt_hit = false;

        if excluded_move.is_none() {
            if let Some((tm, ts, te, td, tb)) = self.tt.probe(self.board.hash, ply) {
                tt_hit = true;
                tt_move = tm;
                tt_score = ts;
                tt_eval = te;
                tt_depth = td;
                tt_bound = tb;
                if ply > 0 && !pv_node && td >= depth as i16 {
                    match tb {
                        TT_EXACT => return ts,
                        TT_LOWER if ts >= beta => return ts,
                        TT_UPPER if ts <= alpha => return ts,
                        _ => {}
                    }
                }
            }
        }

        // Internal Iterative Reductions (IIR)
        if depth >= 4 && tt_move.is_none() && excluded_move.is_none() {
            depth -= 1;
        }

        let mut raw_eval = -INF;
        let static_eval = if in_check {
            -INF
        } else {
            raw_eval = if tt_hit && tt_eval != EVAL_NONE {
                tt_eval as i32
            } else {
                evaluate_fast(self.board, &mut self.state.pawn_table)
            };
            (raw_eval + self.correction_value()).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
        };
        self.eval_stack[ply] = static_eval;

        let improving = if in_check {
            false
        } else if ply >= 2 && self.eval_stack[ply - 2] > -INF {
            static_eval > self.eval_stack[ply - 2]
        } else if ply >= 4 && self.eval_stack[ply - 4] > -INF {
            static_eval > self.eval_stack[ply - 4]
        } else {
            false
        };

        // Razoring at shallow depth
        if ply > 0
            && !pv_node
            && !in_check
            && excluded_move.is_none()
            && depth <= 2
            && alpha.abs() < MATE_BOUND
            && static_eval + 175 * depth <= alpha
        {
            let r_score = self.qsearch(ply, alpha, beta, 0);
            if self.aborted {
                return 0;
            }
            if r_score <= alpha {
                return r_score;
            }
        }

        // Reverse Futility Pruning (RFP) modulated by `improving`
        if ply > 0
            && !pv_node
            && !in_check
            && excluded_move.is_none()
            && depth <= 7
            && beta.abs() < MATE_BOUND
        {
            let margin = 75 * depth - if improving { 25 } else { 0 };
            if static_eval - margin >= beta {
                return static_eval - margin;
            }
        }

        // Null-Move Pruning (NMP) with dynamic R + verification search
        if ply > 0
            && !pv_node
            && !in_check
            && excluded_move.is_none()
            && allow_null
            && depth >= 3
            && static_eval >= beta
            && beta.abs() < MATE_BOUND
            && self.board.has_non_pawn_material(self.board.side)
        {
            let r = (3 + depth / 4 + ((static_eval - beta) / 200).clamp(0, 3)).min(depth);
            self.move_stack[ply] = (Move::NONE, PieceType::Pawn);
            self.board.make_null_move();
            let score = -self.alpha_beta(
                (depth - 1 - r).max(0),
                ply + 1,
                -beta,
                -beta + 1,
                false,
                Move::NONE,
                Move::NONE,
                double_exts,
            );
            self.board.unmake_null_move();
            if self.aborted {
                return 0;
            }
            if score >= beta && score < MATE_BOUND {
                if depth >= 10 {
                    let v = self.alpha_beta(
                        (depth - r).max(1),
                        ply,
                        beta - 1,
                        beta,
                        false,
                        prev_move,
                        Move::NONE,
                        double_exts,
                    );
                    if self.aborted {
                        return 0;
                    }
                    if v >= beta {
                        return beta;
                    }
                } else {
                    return beta;
                }
            }
        }

        // ProbCut (depth >= 5, non-PV, not in check)
        if ply > 0
            && !pv_node
            && !in_check
            && excluded_move.is_none()
            && depth >= 5
            && beta.abs() < MATE_BOUND
        {
            let prob_beta = (beta + 180).min(MATE_BOUND - 1);
            let prob_depth = depth - 4;
            let skip_pc = tt_hit
                && tt_depth >= prob_depth as i16
                && tt_score < prob_beta
                && (tt_bound == TT_UPPER || tt_bound == TT_EXACT);
            if !skip_pc {
                let pc_caps = generate_legal_moves(self.board, true);
                let needed_see = (prob_beta - static_eval).max(1);
                for i in 0..pc_caps.len {
                    let mv = pc_caps.moves[i];
                    if self.board.see(mv) < needed_see {
                        continue;
                    }
                    let moving_pt = self.board.mailbox[mv.from_sq() as usize]
                        .map(|(_, p)| p)
                        .unwrap_or(PieceType::Pawn);
                    self.move_stack[ply] = (mv, moving_pt);
                    self.board.make_move(mv);
                    let mut score = -self.qsearch(ply + 1, -prob_beta, -prob_beta + 1, 0);
                    if !self.aborted && score >= prob_beta && prob_depth > 0 {
                        score = -self.alpha_beta(
                            prob_depth,
                            ply + 1,
                            -prob_beta,
                            -prob_beta + 1,
                            true,
                            mv,
                            Move::NONE,
                            double_exts,
                        );
                    }
                    self.board.unmake_move();
                    if self.aborted {
                        return 0;
                    }
                    if score >= prob_beta {
                        self.tt.store(
                            self.board.hash,
                            mv,
                            score,
                            raw_eval.clamp(-30000, 30000) as i16,
                            (prob_depth + 1) as i16,
                            TT_LOWER,
                            ply,
                        );
                        return score;
                    }
                }
            }
        }

        let orig_alpha = alpha;
        let mut best_move = Move::NONE;
        let mut best_score = -INF;
        let mut quiet_tried: [Move; 64] = [Move::NONE; 64];
        let mut quiet_pts: [PieceType; 64] = [PieceType::Pawn; 64];
        let mut quiet_count = 0usize;
        let mut caps_tried: [(Move, PieceType, PieceType); 32] =
            [(Move::NONE, PieceType::Pawn, PieceType::Pawn); 32];
        let mut caps_count = 0usize;
        let mut legal_played = 0usize;
        let side_idx = self.board.side.idx();
        let countermove = if !prev_move.is_none() {
            self.state.countermoves[side_idx][prev_move.from_sq() as usize]
                [prev_move.to_sq() as usize]
        } else {
            Move::NONE
        };

        // At root (ply == 0) or when in check, use full legal move list (handles avoid_set + evasions cleanly)
        if ply == 0 || in_check {
            let moves = generate_legal_moves(self.board, false);
            if moves.len == 0 {
                return if in_check {
                    -MATE_SCORE + ply as i32
                } else {
                    0
                };
            }
            let mut scored: [(i32, Move); 256] = [(0, Move::NONE); 256];
            let mut move_count = 0usize;
            for i in 0..moves.len {
                let mv = moves.moves[i];
                if mv == excluded_move {
                    continue;
                }
                if ply == 0 && self.strict_avoid && self.avoid_set.contains(&mv) {
                    continue;
                }
                let mut s = self.move_score(mv, tt_move, ply, prev_move);
                if ply == 0 && !self.strict_avoid && self.avoid_set.contains(&mv) {
                    s -= 50_000;
                }
                scored[move_count] = (s, mv);
                move_count += 1;
            }
            if move_count == 0 && excluded_move.is_none() {
                for i in 0..moves.len {
                    let mv = moves.moves[i];
                    scored[i] = (self.move_score(mv, tt_move, ply, prev_move), mv);
                }
                move_count = moves.len;
            }
            if move_count == 0 {
                return alpha;
            }
            scored[..move_count].sort_unstable_by(|a, b| b.0.cmp(&a.0));
            best_move = scored[0].1;

            for i in 0..move_count {
                let mv = scored[i].1;
                match self.try_move_in_ab(
                    mv,
                    depth,
                    ply,
                    &mut alpha,
                    beta,
                    pv_node,
                    in_check,
                    improving,
                    static_eval,
                    tt_move,
                    tt_hit,
                    tt_depth,
                    tt_bound,
                    tt_score,
                    prev_move,
                    excluded_move,
                    countermove,
                    double_exts,
                    &mut legal_played,
                    &mut best_score,
                    &mut best_move,
                    &mut quiet_tried,
                    &mut quiet_pts,
                    &mut quiet_count,
                    &mut caps_tried,
                    &mut caps_count,
                ) {
                    MoveStep::Continue => {}
                    MoveStep::Cutoff(_) => break,
                    MoveStep::DirectReturn(v) => return v,
                }
            }
        } else {
            // Staged Move Picking for ply > 0, !in_check
            let mut cutoff = false;
            let mut tried_tt = Move::NONE;

            // Stage 0: TT Move (no movegen at all!)
            if !tt_move.is_none() && tt_move != excluded_move && self.board.is_legal(tt_move) {
                tried_tt = tt_move;
                best_move = tt_move;
                match self.try_move_in_ab(
                    tt_move,
                    depth,
                    ply,
                    &mut alpha,
                    beta,
                    pv_node,
                    false,
                    improving,
                    static_eval,
                    tt_move,
                    tt_hit,
                    tt_depth,
                    tt_bound,
                    tt_score,
                    prev_move,
                    excluded_move,
                    countermove,
                    double_exts,
                    &mut legal_played,
                    &mut best_score,
                    &mut best_move,
                    &mut quiet_tried,
                    &mut quiet_pts,
                    &mut quiet_count,
                    &mut caps_tried,
                    &mut caps_count,
                ) {
                    MoveStep::Continue => {}
                    MoveStep::Cutoff(_) => cutoff = true,
                    MoveStep::DirectReturn(v) => return v,
                }
            }

            // Stage 1: Winning/Equal Captures & Promotions
            let mut bad_caps: [(i32, Move); 64] = [(0, Move::NONE); 64];
            let mut bad_cap_len = 0usize;

            if !cutoff {
                let caps = generate_legal_moves(self.board, true);
                let mut cap_scores: [(i32, Move); 128] = [(0, Move::NONE); 128];
                let mut cap_len = 0usize;
                for i in 0..caps.len {
                    let mv = caps.moves[i];
                    if mv == tried_tt || mv == excluded_move {
                        continue;
                    }
                    cap_scores[cap_len] = (self.score_capture(mv), mv);
                    cap_len += 1;
                }
                for i in 0..cap_len {
                    let mut best_i = i;
                    let mut best_s = cap_scores[i].0;
                    for j in (i + 1)..cap_len {
                        if cap_scores[j].0 > best_s {
                            best_s = cap_scores[j].0;
                            best_i = j;
                        }
                    }
                    if best_i != i {
                        cap_scores.swap(i, best_i);
                    }
                    let mv = cap_scores[i].1;
                    if mv.promo_raw() == 0 {
                        let see = self.board.see(mv);
                        if see < 0 {
                            if bad_cap_len < 64 {
                                bad_caps[bad_cap_len] = (see * 16 + cap_scores[i].0 / 16, mv);
                                bad_cap_len += 1;
                            }
                            continue;
                        }
                    }
                    if best_move.is_none() {
                        best_move = mv;
                    }
                    match self.try_move_in_ab(
                        mv,
                        depth,
                        ply,
                        &mut alpha,
                        beta,
                        pv_node,
                        false,
                        improving,
                        static_eval,
                        tt_move,
                        tt_hit,
                        tt_depth,
                        tt_bound,
                        tt_score,
                        prev_move,
                        excluded_move,
                        countermove,
                        double_exts,
                        &mut legal_played,
                        &mut best_score,
                        &mut best_move,
                        &mut quiet_tried,
                        &mut quiet_pts,
                        &mut quiet_count,
                        &mut caps_tried,
                        &mut caps_count,
                    ) {
                        MoveStep::Continue => {}
                        MoveStep::Cutoff(_) => {
                            cutoff = true;
                            break;
                        }
                        MoveStep::DirectReturn(v) => return v,
                    }
                }
            }

            // Stage 2: Killers & Countermove (before generating quiets!)
            let mut tried_special = [Move::NONE; 3];
            let mut special_cnt = 0usize;
            if !cutoff {
                let specials = [self.killers[ply][0], self.killers[ply][1], countermove];
                for &sm in &specials {
                    if sm.is_none() || sm == tried_tt || sm == excluded_move {
                        continue;
                    }
                    if tried_special[..special_cnt].contains(&sm) {
                        continue;
                    }
                    let to = sm.to_sq() as usize;
                    if self.board.mailbox[to].is_some() || sm.is_ep() || sm.promo_raw() != 0 {
                        continue;
                    }
                    if !self.board.is_legal(sm) {
                        continue;
                    }
                    tried_special[special_cnt] = sm;
                    special_cnt += 1;
                    if best_move.is_none() {
                        best_move = sm;
                    }
                    match self.try_move_in_ab(
                        sm,
                        depth,
                        ply,
                        &mut alpha,
                        beta,
                        pv_node,
                        false,
                        improving,
                        static_eval,
                        tt_move,
                        tt_hit,
                        tt_depth,
                        tt_bound,
                        tt_score,
                        prev_move,
                        excluded_move,
                        countermove,
                        double_exts,
                        &mut legal_played,
                        &mut best_score,
                        &mut best_move,
                        &mut quiet_tried,
                        &mut quiet_pts,
                        &mut quiet_count,
                        &mut caps_tried,
                        &mut caps_count,
                    ) {
                        MoveStep::Continue => {}
                        MoveStep::Cutoff(_) => {
                            cutoff = true;
                            break;
                        }
                        MoveStep::DirectReturn(v) => return v,
                    }
                }
            }

            // Stage 3: Quiet moves
            if !cutoff {
                let quiets = generate_legal_quiets(self.board);
                let mut q_scores: [(i32, Move); 256] = [(0, Move::NONE); 256];
                let mut q_len = 0usize;
                for i in 0..quiets.len {
                    let mv = quiets.moves[i];
                    if mv == tried_tt
                        || mv == excluded_move
                        || tried_special[..special_cnt].contains(&mv)
                    {
                        continue;
                    }
                    let pt = self.board.mailbox[mv.from_sq() as usize]
                        .map(|(_, p)| p)
                        .unwrap_or(PieceType::Pawn);
                    q_scores[q_len] = (self.quiet_history(mv, pt, ply), mv);
                    q_len += 1;
                }
                for i in 0..q_len {
                    let mut best_i = i;
                    let mut best_s = q_scores[i].0;
                    for j in (i + 1)..q_len {
                        if q_scores[j].0 > best_s {
                            best_s = q_scores[j].0;
                            best_i = j;
                        }
                    }
                    if best_i != i {
                        q_scores.swap(i, best_i);
                    }
                    let mv = q_scores[i].1;
                    if best_move.is_none() {
                        best_move = mv;
                    }
                    match self.try_move_in_ab(
                        mv,
                        depth,
                        ply,
                        &mut alpha,
                        beta,
                        pv_node,
                        false,
                        improving,
                        static_eval,
                        tt_move,
                        tt_hit,
                        tt_depth,
                        tt_bound,
                        tt_score,
                        prev_move,
                        excluded_move,
                        countermove,
                        double_exts,
                        &mut legal_played,
                        &mut best_score,
                        &mut best_move,
                        &mut quiet_tried,
                        &mut quiet_pts,
                        &mut quiet_count,
                        &mut caps_tried,
                        &mut caps_count,
                    ) {
                        MoveStep::Continue => {}
                        MoveStep::Cutoff(_) => {
                            cutoff = true;
                            break;
                        }
                        MoveStep::DirectReturn(v) => return v,
                    }
                }
            }

            // Stage 4: Deferred Bad Captures (SEE < 0)
            if !cutoff && bad_cap_len > 0 {
                for i in 0..bad_cap_len {
                    let mut best_i = i;
                    let mut best_s = bad_caps[i].0;
                    for j in (i + 1)..bad_cap_len {
                        if bad_caps[j].0 > best_s {
                            best_s = bad_caps[j].0;
                            best_i = j;
                        }
                    }
                    if best_i != i {
                        bad_caps.swap(i, best_i);
                    }
                    let mv = bad_caps[i].1;
                    if best_move.is_none() {
                        best_move = mv;
                    }
                    match self.try_move_in_ab(
                        mv,
                        depth,
                        ply,
                        &mut alpha,
                        beta,
                        pv_node,
                        false,
                        improving,
                        static_eval,
                        tt_move,
                        tt_hit,
                        tt_depth,
                        tt_bound,
                        tt_score,
                        prev_move,
                        excluded_move,
                        countermove,
                        double_exts,
                        &mut legal_played,
                        &mut best_score,
                        &mut best_move,
                        &mut quiet_tried,
                        &mut quiet_pts,
                        &mut quiet_count,
                        &mut caps_tried,
                        &mut caps_count,
                    ) {
                        MoveStep::Continue => {}
                        MoveStep::Cutoff(_) => break,
                        MoveStep::DirectReturn(v) => return v,
                    }
                }
            }

            if legal_played == 0 {
                return if excluded_move.is_none() { 0 } else { alpha };
            }
        }

        if excluded_move.is_none() {
            let bound = if best_score >= beta {
                TT_LOWER
            } else if best_score > orig_alpha {
                TT_EXACT
            } else {
                TT_UPPER
            };
            let store_eval = if in_check {
                EVAL_NONE
            } else {
                raw_eval.clamp(-30000, 30000) as i16
            };
            self.tt.store(
                self.board.hash,
                best_move,
                best_score,
                store_eval,
                depth as i16,
                bound,
                ply,
            );

            // Update Pawn + Non-Pawn Correction History
            if !in_check && best_score.abs() < MATE_BOUND {
                let best_is_tactical = !best_move.is_none()
                    && (self.board.mailbox[best_move.to_sq() as usize].is_some()
                        || best_move.is_ep()
                        || best_move.promo_raw() != 0);
                if !best_is_tactical
                    && (bound == TT_EXACT
                        || (bound == TT_LOWER && best_score > static_eval)
                        || (bound == TT_UPPER && best_score < static_eval))
                {
                    self.update_correction(best_score - static_eval, depth);
                }
            }
        }
        best_score
    }
}

fn allocate_time_ms(board: &Board, limits: &SearchLimits) -> (u64, u64) {
    if limits.infinite {
        return (3_600_000, 3_600_000);
    }
    if let Some(mt) = limits.movetime_ms {
        let hard = mt.saturating_sub(25).max(20);
        let soft = (hard * 84) / 100;
        return (soft.max(15), hard);
    }
    let (rem, inc) = match board.side {
        Color::White => (limits.wtime_ms, limits.winc_ms.unwrap_or(0)),
        Color::Black => (limits.btime_ms, limits.binc_ms.unwrap_or(0)),
    };
    if let Some(remain) = rem {
        let moves_to_go = 28u64;
        let base = remain / moves_to_go + (inc * 7) / 10;
        let hard = (remain / 3)
            .min(base * 2 + 50)
            .max(20)
            .min(remain.saturating_sub(30).max(15));
        let soft = ((base * 9) / 10).min(hard).max(15);
        return (soft, hard);
    }
    (2500, 2950)
}

fn classify_bucket(board: &mut Board, mv: Move, threat_target: Option<u8>) -> &'static str {
    let to = mv.to_sq();
    let is_cap = board.mailbox[to as usize].is_some() || mv.is_ep();
    let is_promo = mv.promo_raw() != 0;
    let moving_pt = board.mailbox[mv.from_sq() as usize]
        .map(|(_, p)| p)
        .unwrap_or(PieceType::Pawn);

    board.make_move(mv);
    let gives_check = board.in_check();
    board.unmake_move();

    if gives_check || mv.promo_piece() == Some(PieceType::Queen) {
        return "Forcing Check/Mate";
    }
    if is_cap || is_promo {
        return "Tactical Capture/Promo";
    }
    if let Some(tt) = threat_target {
        if mv.from_sq() == tt || mv.to_sq() == tt {
            return "Threat Defense";
        }
    }
    if mv.is_castle()
        || moving_pt == PieceType::Rook && rel_rank(board.side, to) == 6
        || (moving_pt == PieceType::Knight || moving_pt == PieceType::Bishop)
            && rel_rank(board.side, mv.from_sq()) == 0
    {
        return "Positional Plan";
    }
    "Quiet/Prophylaxis"
}

fn scan_opponent_threat(
    board: &mut Board,
    tt: &TranspositionTable,
    state: &mut SearchState,
    base_eval: i32,
) -> (String, Option<u8>) {
    if board.in_check() {
        return ("In check - must answer immediately".to_string(), None);
    }
    board.make_null_move();
    let stop = AtomicBool::new(false);
    let local_stop = AtomicBool::new(false);
    let nodes = AtomicU64::new(0);
    let mut scanner = Searcher::new(
        board,
        tt,
        state,
        &stop,
        &local_stop,
        &nodes,
        25,
        35,
        30_000,
        true,
        &[],
        false,
    );
    let score = scanner.alpha_beta(3, 0, -INF, INF, false, Move::NONE, Move::NONE, 0);
    let threat_mv = if scanner.pv_len[0] > 0 {
        scanner.pv_table[0][0]
    } else {
        Move::NONE
    };
    board.unmake_null_move();

    if threat_mv.is_none() {
        return ("No acute tactical threat".to_string(), None);
    }
    let delta = score + base_eval;
    if score >= MATE_BOUND {
        return (
            format!("Opponent threatens mate via {}", threat_mv.to_uci()),
            Some(threat_mv.to_sq()),
        );
    }
    if delta >= 80 {
        return (
            format!("{} (+{} cp if unaddressed)", threat_mv.to_uci(), delta),
            Some(threat_mv.to_sq()),
        );
    }
    ("No acute tactical threat".to_string(), None)
}

fn mate_distance(score: i32) -> Option<i32> {
    if score > MATE_BOUND {
        let plies = MATE_SCORE - score;
        Some((plies + 1) / 2)
    } else if score < -MATE_BOUND {
        let plies = MATE_SCORE + score;
        Some(-((plies + 1) / 2))
    } else {
        None
    }
}

#[allow(dead_code)]
pub fn search_position<F>(
    board: &mut Board,
    tt: &TranspositionTable,
    state: &mut SearchState,
    limits: &SearchLimits,
    stop: Arc<AtomicBool>,
    on_info: F,
) -> SearchResult
where
    F: FnMut(&str),
{
    let mut worker_states = Vec::new();
    search_position_smp(board, tt, state, &mut worker_states, limits, stop, on_info)
}

pub fn search_position_smp<F>(
    board: &mut Board,
    tt: &TranspositionTable,
    state: &mut SearchState,
    worker_states: &mut Vec<SearchState>,
    limits: &SearchLimits,
    stop: Arc<AtomicBool>,
    mut on_info: F,
) -> SearchResult
where
    F: FnMut(&str),
{
    tt.new_search();
    state.age();
    let num_threads = limits.threads.clamp(1, 16);
    while worker_states.len() < num_threads.saturating_sub(1) {
        worker_states.push(SearchState::new());
    }
    for ws in worker_states.iter_mut().take(num_threads.saturating_sub(1)) {
        ws.age();
    }

    let summary = analyze_position(board);
    let (soft_ms, hard_ms) = allocate_time_ms(board, limits);
    let max_nodes = limits.max_nodes.unwrap_or(u64::MAX);

    let legal = generate_legal_moves(board, false);
    if legal.len == 0 {
        return SearchResult {
            best_move: Move::NONE,
            score_cp: 0,
            is_mate: None,
            depth: 0,
            nodes: 0,
            summary,
            opponent_threat: "Game over".to_string(),
            candidates: Vec::new(),
            comment: "No legal moves available.".to_string(),
        };
    }

    let (opponent_threat, threat_target) = if hard_ms >= 90 && limits.max_depth >= 2 {
        scan_opponent_threat(board, tt, state, summary.eval_cp)
    } else {
        ("Quick search - threat scan skipped".to_string(), None)
    };

    let mut best_move = legal.moves[0];
    if limits.strict_avoid {
        for &m in legal.as_slice() {
            let u = m.to_uci();
            if !limits.avoid_moves.iter().any(|a| a == &u) {
                best_move = m;
                break;
            }
        }
    }
    let mut best_score = summary.eval_cp;
    let mut best_pv = vec![best_move];
    let mut completed_depth = 0;

    let mut cand_map: Vec<(Move, &'static str, i32, Vec<Move>)> = legal
        .as_slice()
        .iter()
        .filter(|m| {
            !limits.strict_avoid || !limits.avoid_moves.iter().any(|a| a == &m.to_uci())
        })
        .map(|&m| (m, classify_bucket(board, m, threat_target), -INF, vec![m]))
        .collect();
    if cand_map.is_empty() {
        for &m in legal.as_slice() {
            cand_map.push((m, classify_bucket(board, m, threat_target), -INF, vec![m]));
        }
    }

    let search_start = Instant::now();
    let max_depth = limits.max_depth.clamp(1, (MAX_PLY - 4) as i32);
    let elapsed_pre = search_start.elapsed().as_millis() as u64;
    let rem_soft = soft_ms.saturating_sub(elapsed_pre).max(15);
    let rem_hard = hard_ms.saturating_sub(elapsed_pre).max(20);

    let local_stop = AtomicBool::new(false);
    let shared_nodes = AtomicU64::new(0);
    let root_eval = summary.eval_cp;
    let base_board = board.clone();

    let (probe_best_move, probe_best_score, probe_completed_depth) = std::thread::scope(|s| {
        for (idx, w_state) in worker_states
            .iter_mut()
            .take(num_threads.saturating_sub(1))
            .enumerate()
        {
            let tid = idx + 1;
            let mut w_board = base_board.clone();
            let stop_ref = stop.as_ref();
            let local_stop_ref = &local_stop;
            let shared_nodes_ref = &shared_nodes;
            let avoid_ref = &limits.avoid_moves;
            let strict_avoid = limits.strict_avoid;
            s.spawn(move || {
                let mut helper = Searcher::new(
                    &mut w_board,
                    tt,
                    w_state,
                    stop_ref,
                    local_stop_ref,
                    shared_nodes_ref,
                    rem_hard,
                    rem_hard,
                    max_nodes,
                    false,
                    avoid_ref,
                    strict_avoid,
                );
                let mut h_prev = 0i32;
                let start_d = 1 + (tid as i32 % 3);
                for depth in start_d..=max_depth {
                    if helper.aborted
                        || stop_ref.load(Ordering::Relaxed)
                        || local_stop_ref.load(Ordering::Relaxed)
                    {
                        break;
                    }
                    if depth >= 5 && ((depth + tid as i32) & 1) == 0 {
                        continue;
                    }
                    helper.root_depth = depth;
                    let mut delta = 25 + ((tid as i32) & 3) * 8;
                    let mut alpha = -INF;
                    let mut beta = INF;
                    if depth >= 4 && h_prev.abs() < MATE_BOUND {
                        alpha = (h_prev - delta).max(-INF);
                        beta = (h_prev + delta).min(INF);
                    }
                    let mut iter_score;
                    loop {
                        iter_score = helper.alpha_beta(
                            depth,
                            0,
                            alpha,
                            beta,
                            true,
                            Move::NONE,
                            Move::NONE,
                            0,
                        );
                        if helper.aborted {
                            break;
                        }
                        if iter_score <= alpha {
                            beta = (alpha + beta) / 2;
                            delta = delta + delta / 2 + 5;
                            if delta >= 500 {
                                alpha = -INF;
                                beta = INF;
                            } else {
                                alpha = (iter_score - delta).max(-INF);
                            }
                        } else if iter_score >= beta {
                            delta = delta + delta / 2 + 5;
                            if delta >= 500 {
                                alpha = -INF;
                                beta = INF;
                            } else {
                                beta = (iter_score + delta).min(INF);
                            }
                        } else {
                            break;
                        }
                    }
                    if helper.aborted {
                        break;
                    }
                    h_prev = iter_score;
                    if iter_score != helper.contempt && iter_score != -helper.contempt {
                        let eff_adv = if root_eval <= -120 && iter_score < 200 {
                            root_eval
                        } else {
                            iter_score
                        };
                        helper.contempt = compute_contempt(eff_adv);
                    }
                }
                helper.flush_nodes();
            });
        }

        // Main thread iterative deepening
        let mut searcher = Searcher::new(
            board,
            tt,
            state,
            stop.as_ref(),
            &local_stop,
            &shared_nodes,
            rem_soft,
            rem_hard,
            max_nodes,
            true,
            &limits.avoid_moves,
            limits.strict_avoid,
        );

        let mut prev_score = 0i32;

        for depth in 1..=max_depth {
            if depth > 1 && Instant::now() >= searcher.soft_deadline {
                break;
            }
            if searcher.aborted {
                break;
            }
            searcher.root_depth = depth;

            let mut alpha = -INF;
            let mut beta = INF;
            let mut delta = 25i32;
            if depth >= 4 && prev_score.abs() < MATE_BOUND {
                alpha = (prev_score - delta).max(-INF);
                beta = (prev_score + delta).min(INF);
            }

            let mut iter_score;
            loop {
                iter_score = searcher.alpha_beta(
                    depth,
                    0,
                    alpha,
                    beta,
                    true,
                    Move::NONE,
                    Move::NONE,
                    0,
                );
                if searcher.aborted {
                    break;
                }
                if iter_score <= alpha {
                    beta = (alpha + beta) / 2;
                    delta = delta + delta / 2 + 5;
                    if delta >= 500 {
                        alpha = -INF;
                        beta = INF;
                    } else {
                        alpha = (iter_score - delta).max(-INF);
                    }
                } else if iter_score >= beta {
                    delta = delta + delta / 2 + 5;
                    if delta >= 500 {
                        alpha = -INF;
                        beta = INF;
                    } else {
                        beta = (iter_score + delta).min(INF);
                    }
                } else {
                    break;
                }
            }

            if searcher.aborted {
                break;
            }

            completed_depth = depth;
            prev_score = iter_score;
            best_score = iter_score;
            if iter_score != searcher.contempt && iter_score != -searcher.contempt {
                let eff_adv = if root_eval <= -120 && iter_score < 200 {
                    root_eval
                } else {
                    iter_score
                };
                searcher.contempt = compute_contempt(eff_adv);
            }
            if searcher.pv_len[0] > 0 {
                best_move = searcher.pv_table[0][0];
                best_pv = searcher.pv_table[0][..searcher.pv_len[0]].to_vec();
            }

            if let Some(entry) = cand_map.iter_mut().find(|c| c.0 == best_move) {
                entry.2 = best_score;
                entry.3 = best_pv.clone();
            }

            searcher.flush_nodes();
            let cur_nodes = shared_nodes.load(Ordering::Relaxed).max(searcher.nodes);
            let elapsed_ms = search_start.elapsed().as_millis().max(1) as u64;
            let nps = (cur_nodes * 1000) / elapsed_ms;
            let score_str = if let Some(m) = mate_distance(best_score) {
                format!("mate {m}")
            } else {
                format!("cp {best_score}")
            };
            let pv_str: String = best_pv
                .iter()
                .map(|m| m.to_uci())
                .collect::<Vec<_>>()
                .join(" ");
            let hashfull = searcher.tt.hashfull_permille();
            on_info(&format!(
                "info depth {} seldepth {} score {} nodes {} nps {} hashfull {} time {} pv {}",
                depth,
                searcher.seldepth,
                score_str,
                cur_nodes,
                nps,
                hashfull,
                elapsed_ms,
                pv_str
            ));

            if let Some(m) = mate_distance(best_score) {
                if depth >= (m.abs() * 2 + 1).max(5) && !limits.infinite && limits.max_depth == 64 {
                    break;
                }
            }
            if Instant::now() >= searcher.soft_deadline && depth >= 2 {
                break;
            }
        }

        searcher.flush_nodes();
        local_stop.store(true, Ordering::Release);
        (best_move, best_score, completed_depth)
    });

    best_move = probe_best_move;
    best_score = probe_best_score;
    completed_depth = probe_completed_depth;
    let total_nodes = shared_nodes.load(Ordering::Relaxed).max(1);

    // Coherent candidate evaluation: probe top runner-ups after SMP workers joined
    let best_is_avoid = limits.avoid_moves.iter().any(|a| a == &best_move.to_uci());
    let probe_budget_ms = if hard_ms >= 300 { 45 } else { 20 };
    let probe_depth = completed_depth.clamp(2, 6);
    let probe_stop = AtomicBool::new(false);
    let probe_nodes = AtomicU64::new(0);
    let mut probe_searcher = Searcher::new(
        board,
        tt,
        state,
        stop.as_ref(),
        &probe_stop,
        &probe_nodes,
        probe_budget_ms,
        probe_budget_ms,
        u64::MAX,
        true,
        &limits.avoid_moves,
        limits.strict_avoid,
    );

    let mut runner_order: Vec<(i32, usize)> = Vec::with_capacity(cand_map.len());
    for (idx, item) in cand_map.iter().enumerate() {
        if item.0 == best_move {
            continue;
        }
        let s = if item.2 > -INF {
            2_000_000 + item.2
        } else {
            probe_searcher.move_score(item.0, Move::NONE, 0, Move::NONE)
        };
        runner_order.push((s, idx));
    }
    runner_order.sort_unstable_by(|a, b| b.0.cmp(&a.0));

    for &(_, idx) in runner_order.iter().take(6) {
        let mv = cand_map[idx].0;
        if Instant::now() >= probe_searcher.hard_deadline || stop.load(Ordering::Relaxed) {
            break;
        }
        let moving_pt = probe_searcher.board.mailbox[mv.from_sq() as usize]
            .map(|(_, p)| p)
            .unwrap_or(PieceType::Pawn);
        probe_searcher.move_stack[0] = (mv, moving_pt);
        probe_searcher.board.make_move(mv);
        let mut sc = -probe_searcher.alpha_beta(
            probe_depth - 1,
            1,
            -INF,
            INF,
            true,
            mv,
            Move::NONE,
            0,
        );
        let mut pv = vec![mv];
        if !probe_searcher.aborted {
            let child_len = probe_searcher.pv_len[1].min(5);
            for j in 0..child_len {
                pv.push(probe_searcher.pv_table[1][j]);
            }
        }
        probe_searcher.board.unmake_move();

        if !probe_searcher.aborted
            && !best_is_avoid
            && sc > best_score
            && completed_depth > probe_depth
            && Instant::now() < probe_searcher.hard_deadline
        {
            probe_searcher.board.make_move(mv);
            let deep_sc = -probe_searcher.alpha_beta(
                completed_depth - 1,
                1,
                -(best_score + 1),
                -(best_score - 300),
                true,
                mv,
                Move::NONE,
                0,
            );
            if !probe_searcher.aborted {
                sc = deep_sc;
                if probe_searcher.pv_len[1] > 0 {
                    pv = vec![mv];
                    let child_len = probe_searcher.pv_len[1].min(5);
                    for j in 0..child_len {
                        pv.push(probe_searcher.pv_table[1][j]);
                    }
                }
            }
            probe_searcher.board.unmake_move();
        }

        if probe_searcher.aborted {
            probe_searcher.aborted = false;
            if cand_map[idx].2 == -INF {
                probe_searcher.board.make_move(mv);
                let mut fb =
                    -evaluate_fast(probe_searcher.board, &mut probe_searcher.state.pawn_table);
                probe_searcher.board.unmake_move();
                let mv_is_avoid = limits.avoid_moves.iter().any(|a| a == &mv.to_uci());
                if !best_is_avoid && !mv_is_avoid && fb > best_score {
                    fb = best_score;
                }
                cand_map[idx].2 = fb;
            }
            break;
        }

        let mv_is_avoid = limits.avoid_moves.iter().any(|a| a == &mv.to_uci());
        if !best_is_avoid && !mv_is_avoid && sc > best_score {
            sc = best_score;
        }
        cand_map[idx].2 = sc;
        cand_map[idx].3 = pv;
    }

    cand_map.sort_by(|a, b| {
        let a_best = if a.0 == best_move { 1 } else { 0 };
        let b_best = if b.0 == best_move { 1 } else { 0 };
        b_best.cmp(&a_best).then_with(|| b.2.cmp(&a.2))
    });

    let candidates: Vec<CandidateInfo> = cand_map
        .into_iter()
        .take(5)
        .filter(|c| c.2 > -INF)
        .map(|(mv, bucket, sc, pv)| {
            let uci = mv.to_uci();
            let is_avoid = limits.avoid_moves.iter().any(|a| a == &uci);
            let verdict = if mv == best_move {
                if is_avoid {
                    "Chosen despite tool warning (tactical justification)".to_string()
                } else {
                    "Best calculated continuation".to_string()
                }
            } else if is_avoid {
                "Flagged by verification tool".to_string()
            } else if sc + 150 < best_score {
                "Inferior to main line".to_string()
            } else {
                "Playable alternative".to_string()
            };
            CandidateInfo {
                uci,
                bucket,
                score_cp: sc,
                is_mate: mate_distance(sc),
                pv: pv.into_iter().map(|m| m.to_uci()).collect(),
                verdict,
            }
        })
        .collect();

    let chosen_uci = best_move.to_uci();
    let score_word = if let Some(m) = mate_distance(best_score) {
        format!("mate in {}", m.abs())
    } else {
        format!("{:+.2} pawns", best_score as f64 / 100.0)
    };
    let comment = format!(
        "{} ({}, depth {}, eval {}): playing {} - {}",
        summary.phase_name,
        chosen_uci,
        completed_depth,
        score_word,
        chosen_uci,
        summary.plan
    );

    SearchResult {
        best_move,
        score_cp: best_score,
        is_mate: mate_distance(best_score),
        depth: completed_depth,
        nodes: total_nodes,
        summary,
        opponent_threat,
        candidates,
        comment,
    }
}
