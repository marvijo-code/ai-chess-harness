use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::bitboard::rel_rank;
use crate::board::Board;
use crate::eval::{analyze_position, evaluate_fast, game_phase, EvalSummary, PawnTable};
use crate::movegen::{generate_legal_moves, generate_qsearch_moves};
use crate::tt::{TranspositionTable, EVAL_NONE, TT_EXACT, TT_LOWER, TT_UPPER};
use crate::types::{Color, Move, PieceType, INF, MATE_BOUND, MATE_SCORE, MAX_PLY};

const MVV_VAL: [i32; 6] = [100, 320, 330, 500, 900, 10000];
const CONT_SIZE: usize = 6 * 64 * 6 * 64;

pub struct SearchState {
    pub pawn_table: PawnTable,
    pub history: [[[i32; 64]; 64]; 2],
    pub countermoves: [[[Move; 64]; 64]; 2],
    pub cont1: Vec<i16>,
    pub cont2: Vec<i16>,
}

impl SearchState {
    pub fn new() -> Self {
        Self {
            pawn_table: PawnTable::new(),
            history: [[[0; 64]; 64]; 2],
            countermoves: [[[Move::NONE; 64]; 64]; 2],
            cont1: vec![0i16; CONT_SIZE],
            cont2: vec![0i16; CONT_SIZE],
        }
    }

    pub fn clear(&mut self) {
        self.pawn_table.clear();
        self.history = [[[0; 64]; 64]; 2];
        self.countermoves = [[[Move::NONE; 64]; 64]; 2];
        self.cont1.fill(0);
        self.cont2.fill(0);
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

pub struct SearchLimits {
    pub movetime_ms: Option<u64>,
    pub wtime_ms: Option<u64>,
    pub btime_ms: Option<u64>,
    pub winc_ms: Option<u64>,
    pub binc_ms: Option<u64>,
    pub max_depth: i32,
    pub max_nodes: Option<u64>,
    pub infinite: bool,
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

struct Searcher<'a> {
    board: &'a mut Board,
    tt: &'a mut TranspositionTable,
    state: &'a mut SearchState,
    stop: Arc<AtomicBool>,
    soft_deadline: Instant,
    hard_deadline: Instant,
    max_nodes: u64,
    nodes: u64,
    seldepth: usize,
    aborted: bool,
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
        tt: &'a mut TranspositionTable,
        state: &'a mut SearchState,
        stop: Arc<AtomicBool>,
        soft_ms: u64,
        hard_ms: u64,
        max_nodes: u64,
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
        let legal = generate_legal_moves(board, false);
        let mut avoid_set = Vec::new();
        for &mv in legal.as_slice() {
            let u = mv.to_uci();
            if avoid_moves.iter().any(|a| a == &u) {
                avoid_set.push(mv);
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
            stop,
            soft_deadline: now + Duration::from_millis(soft_ms),
            hard_deadline: now + Duration::from_millis(hard_ms),
            max_nodes,
            nodes: 0,
            seldepth: 0,
            aborted: false,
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
    fn check_limits(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if self.nodes >= self.max_nodes {
            self.aborted = true;
            return true;
        }
        if (self.nodes & 2047) == 0
            && (self.stop.load(Ordering::Relaxed) || Instant::now() >= self.hard_deadline)
        {
            self.aborted = true;
            return true;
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
            let victim_val = if mv.is_ep() {
                MVV_VAL[0]
            } else {
                self.board.mailbox[to]
                    .map(|(_, pt)| MVV_VAL[pt.idx()])
                    .unwrap_or(0)
            };
            let attacker_val = self.board.mailbox[from]
                .map(|(_, pt)| MVV_VAL[pt.idx()])
                .unwrap_or(100);
            let see = self.board.see(mv);
            if see >= 0 {
                return 800_000 + victim_val * 10 - attacker_val + see;
            }
            return 100_000 + see;
        }
        if mv == self.killers[ply][0] {
            return 700_000;
        }
        if mv == self.killers[ply][1] {
            return 690_000;
        }
        let side_idx = self.board.side.idx();
        if !prev_move.is_none()
            && mv == self.state.countermoves[side_idx][prev_move.from_sq() as usize][prev_move.to_sq() as usize]
        {
            return 680_000;
        }
        let pt = self.board.mailbox[from].map(|(_, p)| p).unwrap_or(PieceType::Pawn);
        let mut s = 200_000 + self.quiet_history(mv, pt, ply).clamp(-50_000, 50_000);

        // Opening discipline: slight nudge against moving an already-developed minor twice before castling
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
        self.nodes += 1;
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        if ply >= MAX_PLY - 1 {
            return evaluate_fast(self.board, &mut self.state.pawn_table);
        }

        let in_check = self.board.in_check();
        let mut stand_pat = 0;
        if !in_check {
            stand_pat = evaluate_fast(self.board, &mut self.state.pawn_table);
            if stand_pat >= beta {
                return beta;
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
            let to = mv.to_sq() as usize;
            let from = mv.from_sq() as usize;
            let mut s = 0i32;
            if let Some(promo) = mv.promo_piece() {
                s += if promo == PieceType::Queen {
                    50_000
                } else {
                    20_000
                };
            }
            if mv.is_ep() {
                s += 1050;
            } else if let Some((_, cap_pt)) = self.board.mailbox[to] {
                let att_pt = self.board.mailbox[from]
                    .map(|(_, p)| p)
                    .unwrap_or(PieceType::Pawn);
                s += MVV_VAL[cap_pt.idx()] * 10 - MVV_VAL[att_pt.idx()];
            } else {
                s += 500;
            }
            scored[i] = (s, mv);
        }
        scored[..moves.len].sort_unstable_by(|a, b| b.0.cmp(&a.0));

        for i in 0..moves.len {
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
            } else if !in_check && !is_cap && !is_promo {
                if self.board.see(mv) < -20 {
                    continue;
                }
            }

            self.board.make_move(mv);
            let score = -self.qsearch(ply + 1, -beta, -alpha, qply + 1);
            self.board.unmake_move();
            if self.aborted {
                return 0;
            }
            if score >= beta {
                return beta;
            }
            if score > alpha {
                alpha = score;
            }
        }

        alpha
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

        self.nodes += 1;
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

        // Internal Iterative Reductions (IIR) when no TT move is available
        if depth >= 4 && tt_move.is_none() && excluded_move.is_none() {
            depth -= 1;
        }

        let static_eval = if in_check {
            -INF
        } else if tt_hit && tt_eval != EVAL_NONE {
            tt_eval as i32
        } else {
            evaluate_fast(self.board, &mut self.state.pawn_table)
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

        // Null-Move Pruning (NMP) with dynamic R + high-depth verification search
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
            );
            self.board.unmake_null_move();
            if self.aborted {
                return 0;
            }
            if score >= beta && score < MATE_BOUND {
                if depth >= 10 {
                    // Verification search against zugzwang in deep endgames
                    let v = self.alpha_beta(
                        (depth - r).max(1),
                        ply,
                        beta - 1,
                        beta,
                        false,
                        prev_move,
                        Move::NONE,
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

        let orig_alpha = alpha;
        let mut best_move = scored[0].1;
        let mut best_score = -INF;
        let mut quiet_tried: [Move; 64] = [Move::NONE; 64];
        let mut quiet_pts: [PieceType; 64] = [PieceType::Pawn; 64];
        let mut quiet_count = 0usize;
        let mut legal_played = 0usize;
        let side_idx = self.board.side.idx();
        let countermove = if !prev_move.is_none() {
            self.state.countermoves[side_idx][prev_move.from_sq() as usize]
                [prev_move.to_sq() as usize]
        } else {
            Move::NONE
        };

        for i in 0..move_count {
            let mv = scored[i].1;
            let to = mv.to_sq() as usize;
            let from = mv.from_sq() as usize;
            let is_cap = self.board.mailbox[to].is_some() || mv.is_ep();
            let is_promo = mv.promo_raw() != 0;
            let is_tactical = is_cap || is_promo;
            let moving_pt = self.board.mailbox[from]
                .map(|(_, p)| p)
                .unwrap_or(PieceType::Pawn);

            let is_pawn_7th =
                moving_pt == PieceType::Pawn && rel_rank(self.board.side, mv.to_sq()) == 6;
            let gives_check = self.board.gives_check(mv);

            if ply > 0 && !pv_node && !in_check && legal_played > 0 && !gives_check && !is_pawn_7th
            {
                // Late Move Pruning (LMP) modulated by `improving`
                if !is_tactical && depth <= 4 {
                    let lmp_limit = if improving {
                        4 + depth * depth
                    } else {
                        (4 + depth * depth) / 2
                    } as usize;
                    if quiet_count >= lmp_limit {
                        continue;
                    }
                }

                // Futility pruning modulated by `improving`
                if !is_tactical && depth <= 4 && alpha.abs() < MATE_BOUND {
                    let fut_margin = 95 * depth + if improving { 45 } else { 0 };
                    if static_eval + fut_margin <= alpha {
                        continue;
                    }
                }

                // SEE pruning at shallow depths
                if depth <= 6 {
                    let see_thresh = if is_tactical { -100 * depth } else { -70 * depth };
                    if !is_tactical && depth > 4 {
                        // only prune quiets at depth <= 4
                    } else if self.board.see(mv) < see_thresh {
                        continue;
                    }
                }
            }

            // Extensions: Singular extension & passed-pawn-to-7th extension
            let mut ext = 0i32;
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
                );
                if self.aborted {
                    return 0;
                }
                if se_score < singular_beta {
                    ext = 1;
                } else if singular_beta >= beta {
                    return singular_beta;
                }
            } else if is_pawn_7th && ply < 24 {
                ext = 1;
            }

            if !is_tactical && quiet_count < 64 {
                quiet_tried[quiet_count] = mv;
                quiet_pts[quiet_count] = moving_pt;
                quiet_count += 1;
            }

            self.move_stack[ply] = (mv, moving_pt);
            self.board.make_move(mv);
            let new_depth = depth - 1 + ext;

            let mut score;
            if legal_played == 0 {
                score = -self.alpha_beta(
                    new_depth,
                    ply + 1,
                    -beta,
                    -alpha,
                    true,
                    mv,
                    Move::NONE,
                );
            } else {
                let mut r = 0;
                if depth >= 3
                    && legal_played >= 3
                    && !is_tactical
                    && !in_check
                    && !gives_check
                    && !is_pawn_7th
                    && ext == 0
                {
                    r = self.lmr_table[depth.min(63) as usize][legal_played.min(63)];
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
                    -alpha - 1,
                    -alpha,
                    true,
                    mv,
                    Move::NONE,
                );
                if score > alpha && r > 0 && !self.aborted {
                    score = -self.alpha_beta(
                        new_depth,
                        ply + 1,
                        -alpha - 1,
                        -alpha,
                        true,
                        mv,
                        Move::NONE,
                    );
                }
                if score > alpha && score < beta && !self.aborted {
                    score = -self.alpha_beta(
                        new_depth,
                        ply + 1,
                        -beta,
                        -alpha,
                        true,
                        mv,
                        Move::NONE,
                    );
                }
            }
            self.board.unmake_move();
            legal_played += 1;

            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;

                if score > alpha {
                    alpha = score;
                    if excluded_move.is_none() {
                        self.pv_table[ply][0] = mv;
                        let child_len = self.pv_len[ply + 1].min(MAX_PLY - 1);
                        for j in 0..child_len {
                            self.pv_table[ply][j + 1] = self.pv_table[ply + 1][j];
                        }
                        self.pv_len[ply] = child_len + 1;
                    }

                    if alpha >= beta {
                        if !is_tactical {
                            if self.killers[ply][0] != mv {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = mv;
                            }
                            if !prev_move.is_none() {
                                self.state.countermoves[side_idx][prev_move.from_sq() as usize]
                                    [prev_move.to_sq() as usize] = mv;
                            }
                            let bonus = (depth * depth * 12).min(400);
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

                            for q_i in 0..quiet_count {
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
                        }
                        break;
                    }
                }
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
                static_eval.clamp(-30000, 30000) as i16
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
        }
        best_score
    }
}

fn allocate_time_ms(board: &Board, limits: &SearchLimits) -> (u64, u64) {
    if limits.infinite {
        return (3_600_000, 3_600_000);
    }
    if let Some(mt) = limits.movetime_ms {
        let hard = mt.saturating_sub(15).max(20);
        let soft = (hard * 85) / 100;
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
            .min(remain.saturating_sub(25).max(15));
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
    tt: &mut TranspositionTable,
    state: &mut SearchState,
    base_eval: i32,
) -> (String, Option<u8>) {
    if board.in_check() {
        return ("In check - must answer immediately".to_string(), None);
    }
    board.make_null_move();
    let stop = Arc::new(AtomicBool::new(false));
    let mut scanner = Searcher::new(board, tt, state, stop, 30, 40, 40_000, &[], false);
    let score = scanner.alpha_beta(3, 0, -INF, INF, false, Move::NONE, Move::NONE);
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

pub fn search_position<F>(
    board: &mut Board,
    tt: &mut TranspositionTable,
    state: &mut SearchState,
    limits: &SearchLimits,
    stop: Arc<AtomicBool>,
    mut on_info: F,
) -> SearchResult
where
    F: FnMut(&str),
{
    tt.new_search();
    state.age();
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
    let mut total_nodes = 0u64;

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

    let mut searcher = Searcher::new(
        board,
        tt,
        state,
        stop,
        rem_soft,
        rem_hard,
        max_nodes,
        &limits.avoid_moves,
        limits.strict_avoid,
    );

    let root_eval = summary.eval_cp;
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
        total_nodes = searcher.nodes;

        if let Some(entry) = cand_map.iter_mut().find(|c| c.0 == best_move) {
            entry.2 = best_score;
            entry.3 = best_pv.clone();
        }

        let elapsed_ms = search_start.elapsed().as_millis().max(1) as u64;
        let nps = (total_nodes * 1000) / elapsed_ms;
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
            total_nodes,
            nps,
            hashfull,
            elapsed_ms,
            pv_str
        ));

        if mate_distance(best_score).is_some() && depth >= 4 {
            if !limits.infinite && limits.max_depth == 64 {
                break;
            }
        }
        if Instant::now() >= searcher.soft_deadline && depth >= 2 {
            break;
        }
    }

    if total_nodes == 0 {
        total_nodes = searcher.nodes.max(1);
    }

    // Coherent candidate evaluation: probe top runner-ups with alpha-beta at comparable depth
    // so runner-ups never appear with an inflated shallow score above the deeper best line.
    let best_is_avoid = limits.avoid_moves.iter().any(|a| a == &best_move.to_uci());
    let probe_budget_ms = if hard_ms >= 300 { 55 } else { 25 };
    let probe_depth = completed_depth.clamp(2, 6);
    searcher.aborted = false;
    searcher.hard_deadline = Instant::now() + Duration::from_millis(probe_budget_ms);
    searcher.max_nodes = u64::MAX;

    let mut runner_order: Vec<(i32, usize)> = Vec::with_capacity(cand_map.len());
    for (idx, item) in cand_map.iter().enumerate() {
        if item.0 == best_move {
            continue;
        }
        let s = if item.2 > -INF {
            2_000_000 + item.2
        } else {
            searcher.move_score(item.0, Move::NONE, 0, Move::NONE)
        };
        runner_order.push((s, idx));
    }
    runner_order.sort_unstable_by(|a, b| b.0.cmp(&a.0));

    for &(_, idx) in runner_order.iter().take(6) {
        let mv = cand_map[idx].0;
        if Instant::now() >= searcher.hard_deadline {
            break;
        }
        let moving_pt = searcher.board.mailbox[mv.from_sq() as usize]
            .map(|(_, p)| p)
            .unwrap_or(PieceType::Pawn);
        searcher.move_stack[0] = (mv, moving_pt);
        searcher.board.make_move(mv);
        let mut sc = -searcher.alpha_beta(
            probe_depth - 1,
            1,
            -INF,
            INF,
            true,
            mv,
            Move::NONE,
        );
        let mut pv = vec![mv];
        if !searcher.aborted {
            let child_len = searcher.pv_len[1].min(5);
            for j in 0..child_len {
                pv.push(searcher.pv_table[1][j]);
            }
        }
        searcher.board.unmake_move();

        // If shallow probe beat best_score due to horizon, verify at completed_depth (TT is warm)
        if !searcher.aborted
            && !best_is_avoid
            && sc > best_score
            && completed_depth > probe_depth
            && Instant::now() < searcher.hard_deadline
        {
            searcher.board.make_move(mv);
            let deep_sc = -searcher.alpha_beta(
                completed_depth - 1,
                1,
                -(best_score + 1),
                -(best_score - 300),
                true,
                mv,
                Move::NONE,
            );
            if !searcher.aborted {
                sc = deep_sc;
                if searcher.pv_len[1] > 0 {
                    pv = vec![mv];
                    let child_len = searcher.pv_len[1].min(5);
                    for j in 0..child_len {
                        pv.push(searcher.pv_table[1][j]);
                    }
                }
            }
            searcher.board.unmake_move();
        }

        if searcher.aborted {
            searcher.aborted = false;
            if cand_map[idx].2 == -INF {
                searcher.board.make_move(mv);
                cand_map[idx].2 = -evaluate_fast(searcher.board, &mut searcher.state.pawn_table);
                searcher.board.unmake_move();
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
