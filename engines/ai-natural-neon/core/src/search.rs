use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::bitboard::rel_rank;
use crate::board::Board;
use crate::eval::{analyze_position, evaluate, EvalSummary};
use crate::movegen::{generate_legal_moves, generate_qsearch_moves};
use crate::tt::{TranspositionTable, TT_EXACT, TT_LOWER, TT_UPPER};
use crate::types::{Color, Move, PieceType, INF, MATE_BOUND, MATE_SCORE, MAX_PLY};

const MVV_VAL: [i32; 6] = [100, 320, 330, 500, 900, 10000];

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

struct Searcher<'a> {
    board: &'a mut Board,
    tt: &'a mut TranspositionTable,
    stop: Arc<AtomicBool>,
    soft_deadline: Instant,
    hard_deadline: Instant,
    max_nodes: u64,
    nodes: u64,
    seldepth: usize,
    aborted: bool,
    root_history_len: usize,
    root_eval: i32,
    killers: [[Move; 2]; MAX_PLY],
    countermoves: [[Move; 64]; 64],
    history: [[[i32; 64]; 64]; 2],
    eval_stack: [i32; MAX_PLY],
    pv_table: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
    lmr_table: [[i32; 64]; 64],
    avoid_set: Vec<Move>,
    strict_avoid: bool,
}

impl<'a> Searcher<'a> {
    fn new(
        board: &'a mut Board,
        tt: &'a mut TranspositionTable,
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
                let r = 0.65 + (d as f64).ln() * (m as f64).ln() / 2.15;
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
        let root_eval = evaluate(board);
        Self {
            board,
            tt,
            stop,
            soft_deadline: now + Duration::from_millis(soft_ms),
            hard_deadline: now + Duration::from_millis(hard_ms),
            max_nodes,
            nodes: 0,
            seldepth: 0,
            aborted: false,
            root_history_len,
            root_eval,
            killers: [[Move::NONE; 2]; MAX_PLY],
            countermoves: [[Move::NONE; 64]; 64],
            history: [[[0; 64]; 64]; 2],
            eval_stack: [0; MAX_PLY],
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

    fn draw_score(&self) -> i32 {
        if self.root_eval >= 80 {
            -45
        } else if self.root_eval <= -80 {
            20
        } else {
            0
        }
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
                return 880_000;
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
            return 150_000 + see;
        }
        if mv == self.killers[ply][0] {
            return 700_000;
        }
        if mv == self.killers[ply][1] {
            return 690_000;
        }
        if !prev_move.is_none()
            && mv == self.countermoves[prev_move.from_sq() as usize][prev_move.to_sq() as usize]
        {
            return 680_000;
        }
        200_000 + self.history[self.board.side.idx()][from][to].clamp(-100_000, 350_000)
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
            return evaluate(self.board);
        }

        let in_check = self.board.in_check();
        let mut stand_pat = 0;
        if !in_check {
            stand_pat = evaluate(self.board);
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
                let att_pt = self.board.mailbox[from].map(|(_, p)| p).unwrap_or(PieceType::Pawn);
                s += MVV_VAL[cap_pt.idx()] * 10 - MVV_VAL[att_pt.idx()];
            } else {
                s += 500; // quiet check on qply == 0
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
                if stand_pat + victim_val + 180 < alpha {
                    continue;
                }
                if self.board.see(mv) < 0 {
                    continue;
                }
            } else if !in_check && !is_cap && !is_promo {
                // Quiet check at qply == 0: prune if SEE < -50
                if self.board.see(mv) < -50 {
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

    fn alpha_beta(
        &mut self,
        mut depth: i32,
        ply: usize,
        mut alpha: i32,
        mut beta: i32,
        allow_null: bool,
        prev_move: Move,
    ) -> i32 {
        if self.check_limits() {
            return 0;
        }
        self.pv_len[ply] = 0;

        if ply >= MAX_PLY - 1 {
            return evaluate(self.board);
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
        if let Some((tm, tscore, tdepth, tbound)) = self.tt.probe(self.board.hash, ply) {
            tt_move = tm;
            if ply > 0 && !pv_node && tdepth >= depth as i16 {
                match tbound {
                    TT_EXACT => return tscore,
                    TT_LOWER if tscore >= beta => return tscore,
                    TT_UPPER if tscore <= alpha => return tscore,
                    _ => {}
                }
            }
        }

        let static_eval = if in_check {
            -INF
        } else {
            evaluate(self.board)
        };
        self.eval_stack[ply] = static_eval;
        let improving = !in_check && ply >= 2 && self.eval_stack[ply] > self.eval_stack[ply - 2];

        // Reverse Futility Pruning
        if ply > 0
            && !pv_node
            && !in_check
            && depth <= 5
            && beta.abs() < MATE_BOUND
        {
            let margin = 85 * depth - if improving { 20 } else { 0 };
            if static_eval - margin >= beta {
                return static_eval - margin;
            }
        }

        // Null-Move Pruning
        if ply > 0
            && !pv_node
            && !in_check
            && allow_null
            && depth >= 3
            && static_eval >= beta
            && self.board.has_non_pawn_material(self.board.side)
        {
            let r = 2 + depth / 4;
            self.board.make_null_move();
            let score = -self.alpha_beta(
                (depth - 1 - r).max(0),
                ply + 1,
                -beta,
                -beta + 1,
                false,
                Move::NONE,
            );
            self.board.unmake_null_move();
            if self.aborted {
                return 0;
            }
            if score >= beta && score < MATE_BOUND {
                return beta;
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
        // Fallback if strict_avoid filtered all moves
        if move_count == 0 {
            for i in 0..moves.len {
                let mv = moves.moves[i];
                scored[i] = (self.move_score(mv, tt_move, ply, prev_move), mv);
            }
            move_count = moves.len;
        }
        scored[..move_count].sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let orig_alpha = alpha;
        let mut best_move = scored[0].1;
        let mut best_score = -INF;
        let mut quiet_tried: [Move; 64] = [Move::NONE; 64];
        let mut quiet_count = 0usize;

        for i in 0..move_count {
            let mv = scored[i].1;
            let to = mv.to_sq() as usize;
            let from = mv.from_sq() as usize;
            let is_cap = self.board.mailbox[to].is_some() || mv.is_ep();
            let is_promo = mv.promo_raw() != 0;
            let is_tactical = is_cap || is_promo;
            let moving_pt = self.board.mailbox[from].map(|(_, p)| p).unwrap_or(PieceType::Pawn);

            // Passed pawn to 7th extension
            let is_pawn_7th =
                moving_pt == PieceType::Pawn && rel_rank(self.board.side, mv.to_sq()) == 6;

            // Futility pruning at low depth
            if ply > 0
                && !pv_node
                && !in_check
                && i > 0
                && depth <= 3
                && !is_tactical
                && !is_pawn_7th
                && static_eval + 115 * depth <= alpha
            {
                continue;
            }

            if !is_tactical && quiet_count < 64 {
                quiet_tried[quiet_count] = mv;
                quiet_count += 1;
            }

            self.board.make_move(mv);
            let gives_check = self.board.in_check();
            let ext = if is_pawn_7th { 1 } else { 0 };
            let new_depth = depth - 1 + ext;

            let mut score;
            if i == 0 {
                score = -self.alpha_beta(new_depth, ply + 1, -beta, -alpha, true, mv);
            } else {
                let mut r = 0;
                if depth >= 3 && i >= 3 && !is_tactical && !in_check && !gives_check {
                    r = self.lmr_table[depth.min(63) as usize][i.min(63)];
                    if pv_node {
                        r -= 1;
                    }
                    if mv == self.killers[ply][0] || mv == self.killers[ply][1] {
                        r -= 1;
                    }
                    r = r.clamp(0, (new_depth - 1).max(0));
                }

                score = -self.alpha_beta(
                    new_depth - r,
                    ply + 1,
                    -alpha - 1,
                    -alpha,
                    true,
                    mv,
                );
                if score > alpha && r > 0 && !self.aborted {
                    score = -self.alpha_beta(new_depth, ply + 1, -alpha - 1, -alpha, true, mv);
                }
                if score > alpha && score < beta && !self.aborted {
                    score = -self.alpha_beta(new_depth, ply + 1, -beta, -alpha, true, mv);
                }
            }
            self.board.unmake_move();

            if self.aborted {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;

                if score > alpha {
                    alpha = score;
                    // Update PV
                    self.pv_table[ply][0] = mv;
                    let child_len = self.pv_len[ply + 1].min(MAX_PLY - 1);
                    for j in 0..child_len {
                        self.pv_table[ply][j + 1] = self.pv_table[ply + 1][j];
                    }
                    self.pv_len[ply] = child_len + 1;

                    if alpha >= beta {
                        if !is_tactical {
                            if self.killers[ply][0] != mv {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = mv;
                            }
                            if !prev_move.is_none() {
                                self.countermoves[prev_move.from_sq() as usize]
                                    [prev_move.to_sq() as usize] = mv;
                            }
                            let bonus = depth * depth * 16;
                            let side_idx = self.board.side.idx();
                            self.history[side_idx][from][to] =
                                (self.history[side_idx][from][to] + bonus).min(300_000);
                            for &qm in &quiet_tried[..quiet_count] {
                                if qm != mv {
                                    let qf = qm.from_sq() as usize;
                                    let qt = qm.to_sq() as usize;
                                    self.history[side_idx][qf][qt] =
                                        (self.history[side_idx][qf][qt] - bonus / 2).max(-100_000);
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }

        let bound = if best_score >= beta {
            TT_LOWER
        } else if best_score > orig_alpha {
            TT_EXACT
        } else {
            TT_UPPER
        };
        self.tt
            .store(self.board.hash, best_move, best_score, depth as i16, bound, ply);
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
        let hard = (remain / 3).min(base * 2 + 50).max(20).min(remain.saturating_sub(25).max(15));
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
    base_eval: i32,
) -> (String, Option<u8>) {
    if board.in_check() {
        return ("In check - must answer immediately".to_string(), None);
    }
    board.make_null_move();
    let stop = Arc::new(AtomicBool::new(false));
    let mut scanner = Searcher::new(board, tt, stop, 35, 45, 50_000, &[], false);
    let score = scanner.alpha_beta(3, 0, -INF, INF, false, Move::NONE);
    let threat_mv = if scanner.pv_len[0] > 0 {
        scanner.pv_table[0][0]
    } else {
        Move::NONE
    };
    board.unmake_null_move();

    if threat_mv.is_none() {
        return ("No acute tactical threat".to_string(), None);
    }
    let delta = score + base_eval; // if opponent scores much better than -base_eval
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
    limits: &SearchLimits,
    stop: Arc<AtomicBool>,
    mut on_info: F,
) -> SearchResult
where
    F: FnMut(&str),
{
    tt.new_search();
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

    // Layer 2: Opponent Threat Scan (only when budget allows)
    let (opponent_threat, threat_target) = if hard_ms >= 90 && limits.max_depth >= 2 {
        scan_opponent_threat(board, tt, summary.eval_cp)
    } else {
        ("Quick search - threat scan skipped".to_string(), None)
    };

    // Layer 3 & 4: Iterative Deepening with Root Candidate Tracking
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

    // Track per-root-move best score & pv from shallow/root probes + aspiration searches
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

    // Reserve remaining budget after threat scan
    let elapsed_pre = search_start.elapsed().as_millis() as u64;
    let rem_soft = soft_ms.saturating_sub(elapsed_pre).max(15);
    let rem_hard = hard_ms.saturating_sub(elapsed_pre).max(20);

    let mut searcher = Searcher::new(
        board,
        tt,
        stop,
        rem_soft,
        rem_hard,
        max_nodes,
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

        let mut alpha = -INF;
        let mut beta = INF;
        let mut delta = 38i32;
        if depth >= 4 && prev_score.abs() < MATE_BOUND {
            alpha = (prev_score - delta).max(-INF);
            beta = (prev_score + delta).min(INF);
        }

        let mut iter_score;
        loop {
            iter_score = searcher.alpha_beta(depth, 0, alpha, beta, true, Move::NONE);
            if searcher.aborted {
                break;
            }
            if iter_score <= alpha {
                alpha = (alpha - delta).max(-INF);
                delta = (delta * 2).min(INF);
            } else if iter_score >= beta {
                beta = (beta + delta).min(INF);
                delta = (delta * 2).min(INF);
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
        if searcher.pv_len[0] > 0 {
            best_move = searcher.pv_table[0][0];
            best_pv = searcher.pv_table[0][..searcher.pv_len[0]].to_vec();
        }
        total_nodes = searcher.nodes;

        // Update best candidate entry
        if let Some(entry) = cand_map.iter_mut().find(|c| c.0 == best_move) {
            entry.2 = best_score;
            entry.3 = best_pv.clone();
        }

        // Emit standard UCI info line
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
            // Shorten if mate found and not infinite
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

    // Populate runner-up candidate comparisons with real qsearch tactical scores (capped at 35ms)
    searcher.aborted = false;
    searcher.hard_deadline = Instant::now() + Duration::from_millis(35);
    searcher.max_nodes = u64::MAX;
    for item in &mut cand_map {
        if item.2 == -INF {
            if Instant::now() < searcher.hard_deadline {
                searcher.board.make_move(item.0);
                item.2 = -searcher.qsearch(1, -INF, INF, 0);
                searcher.board.unmake_move();
                if searcher.aborted {
                    searcher.aborted = false;
                    searcher.board.make_move(item.0);
                    item.2 = -evaluate(searcher.board);
                    searcher.board.unmake_move();
                }
            } else {
                searcher.board.make_move(item.0);
                item.2 = -evaluate(searcher.board);
                searcher.board.unmake_move();
            }
        }
    }
    cand_map.sort_by(|a, b| {
        let a_best = if a.0 == best_move { 1 } else { 0 };
        let b_best = if b.0 == best_move { 1 } else { 0 };
        b_best.cmp(&a_best).then_with(|| b.2.cmp(&a.2))
    });

    let candidates: Vec<CandidateInfo> = cand_map
        .into_iter()
        .take(5)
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
