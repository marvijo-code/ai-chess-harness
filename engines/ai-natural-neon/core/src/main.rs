mod bitboard;
mod board;
mod eval;
mod movegen;
mod search;
mod tt;
mod types;
mod zobrist;

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread;

use board::Board;
use movegen::parse_uci_move;
use search::{search_position_smp, SearchLimits, SearchResult, SearchState};
#[cfg(test)]
use search::search_position;
use tt::TranspositionTable;

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn format_human_think_json(res: &SearchResult) -> String {
    let mut cands = String::from("[");
    for (idx, c) in res.candidates.iter().enumerate() {
        if idx > 0 {
            cands.push(',');
        }
        let pv_json: Vec<String> = c
            .pv
            .iter()
            .take(6)
            .map(|m| format!("\"{}\"", escape_json(m)))
            .collect();
        let mate_val = match c.is_mate {
            Some(m) => m.to_string(),
            None => "null".to_string(),
        };
        cands.push_str(&format!(
            "{{\"uci\":\"{}\",\"san_or_bucket\":\"{}\",\"bucket\":\"{}\",\"score_cp\":{},\"mate\":{},\"pv\":[{}],\"verdict\":\"{}\"}}",
            escape_json(&c.uci),
            escape_json(&c.bucket),
            escape_json(&c.bucket),
            c.score_cp,
            mate_val,
            pv_json.join(","),
            escape_json(&c.verdict)
        ));
    }
    cands.push(']');

    let mate_root = match res.is_mate {
        Some(m) => m.to_string(),
        None => "null".to_string(),
    };

    format!(
        "{{\"phase\":\"{}\",\"phase_value\":{},\"material_cp\":{},\"eval_cp\":{},\"search_score_cp\":{},\"mate\":{},\"depth\":{},\"nodes\":{},\"passed_pawns_us\":{},\"passed_pawns_them\":{},\"king_safety_us\":\"{}\",\"king_safety_them\":\"{}\",\"plan\":\"{}\",\"opponent_threat\":\"{}\",\"candidates\":{},\"chosen\":\"{}\",\"comment\":\"{}\"}}",
        escape_json(&res.summary.phase_name),
        res.summary.phase,
        res.summary.material_cp,
        res.summary.eval_cp,
        res.score_cp,
        mate_root,
        res.depth,
        res.nodes,
        res.summary.passed_pawns_us,
        res.summary.passed_pawns_them,
        escape_json(&res.summary.king_safety_us),
        escape_json(&res.summary.king_safety_them),
        escape_json(&res.summary.plan),
        escape_json(&res.opponent_threat),
        cands,
        escape_json(&res.best_move.to_uci()),
        escape_json(&res.comment)
    )
}

fn parse_position(line: &str) -> Board {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let mut idx = 1usize;
    let mut board = if tokens.get(idx) == Some(&"startpos") {
        idx += 1;
        Board::startpos()
    } else if tokens.get(idx) == Some(&"fen") {
        idx += 1;
        let mut fen_parts = Vec::new();
        while idx < tokens.len() && tokens[idx] != "moves" {
            fen_parts.push(tokens[idx]);
            idx += 1;
        }
        Board::from_fen(&fen_parts.join(" ")).unwrap_or_else(|_| Board::startpos())
    } else {
        Board::startpos()
    };

    if tokens.get(idx) == Some(&"moves") {
        idx += 1;
        while idx < tokens.len() {
            if let Some(mv) = parse_uci_move(&board, tokens[idx]) {
                board.make_move(mv);
            }
            idx += 1;
        }
    }
    board
}

fn parse_go(line: &str, threads: usize) -> SearchLimits {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let mut limits = SearchLimits {
        movetime_ms: None,
        threads,
        ..Default::default()
    };
    let mut i = 1usize;
    let mut has_time = false;
    while i < tokens.len() {
        match tokens[i] {
            "movetime" if i + 1 < tokens.len() => {
                limits.movetime_ms = tokens[i + 1].parse().ok();
                has_time = true;
                i += 2;
            }
            "wtime" if i + 1 < tokens.len() => {
                limits.wtime_ms = tokens[i + 1].parse().ok();
                has_time = true;
                i += 2;
            }
            "btime" if i + 1 < tokens.len() => {
                limits.btime_ms = tokens[i + 1].parse().ok();
                has_time = true;
                i += 2;
            }
            "winc" if i + 1 < tokens.len() => {
                limits.winc_ms = tokens[i + 1].parse().ok();
                i += 2;
            }
            "binc" if i + 1 < tokens.len() => {
                limits.binc_ms = tokens[i + 1].parse().ok();
                i += 2;
            }
            "depth" if i + 1 < tokens.len() => {
                limits.max_depth = tokens[i + 1].parse().unwrap_or(64);
                has_time = true;
                i += 2;
            }
            "nodes" if i + 1 < tokens.len() => {
                limits.max_nodes = tokens[i + 1].parse().ok();
                has_time = true;
                i += 2;
            }
            "infinite" => {
                limits.infinite = true;
                has_time = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    if !has_time {
        limits.movetime_ms = Some(3000);
    }
    limits
}

fn main() {
    bitboard::init();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    let mut board = Board::startpos();
    let mut tt = TranspositionTable::new(128);
    let mut state = SearchState::new();
    let mut worker_states: Vec<SearchState> = (0..3).map(|_| SearchState::new()).collect();
    let mut threads: usize = 4;
    let mut avoid_moves: Vec<String> = Vec::new();
    let mut strict_avoid = false;
    let stop = Arc::new(AtomicBool::new(false));

    let (tx, rx) = mpsc::channel::<String>();
    let stop_reader = Arc::clone(&stop);
    let _reader_handle = thread::spawn(move || {
        let stdin = io::stdin();
        for line_res in stdin.lock().lines() {
            let line = match line_res {
                Ok(l) => l,
                Err(_) => break,
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let first = trimmed.split_whitespace().next().unwrap_or("");
            if first == "stop" {
                stop_reader.store(true, Ordering::Release);
                continue;
            }
            if first == "quit" {
                stop_reader.store(true, Ordering::Release);
                let _ = tx.send("quit".to_string());
                break;
            }
            if tx.send(trimmed.to_string()).is_err() {
                break;
            }
        }
    });

    while let Ok(trimmed) = rx.recv() {
        let first = trimmed.split_whitespace().next().unwrap_or("");
        match first {
            "uci" => {
                let _ = writeln!(out, "id name ai_natural_neon");
                let _ = writeln!(out, "id author Marvijo + Gemini 4 Neon");
                let _ = writeln!(out, "option name Hash type spin default 128 min 1 max 2048");
                let _ = writeln!(out, "option name Threads type spin default 4 min 1 max 16");
                let _ = writeln!(out, "option name AvoidMoves type string default ");
                let _ = writeln!(out, "option name StrictAvoid type check default false");
                let _ = writeln!(out, "uciok");
                let _ = out.flush();
            }
            "isready" => {
                let _ = writeln!(out, "readyok");
                let _ = out.flush();
            }
            "ucinewgame" => {
                tt.clear();
                state.clear();
                for ws in &mut worker_states {
                    ws.clear();
                }
                board = Board::startpos();
                avoid_moves.clear();
                strict_avoid = false;
            }
            "setoption" => {
                if let Some(name_pos) = trimmed.find("name ") {
                    let after_name = &trimmed[name_pos + 5..];
                    let (name, val) = if let Some(val_pos) = after_name.find(" value ") {
                        (
                            after_name[..val_pos].trim(),
                            after_name[val_pos + 7..].trim(),
                        )
                    } else if after_name.ends_with(" value") {
                        (after_name[..after_name.len() - 6].trim(), "")
                    } else {
                        (after_name.trim(), "")
                    };
                    if name.eq_ignore_ascii_case("Hash") {
                        if let Ok(mb) = val.parse::<usize>() {
                            tt = TranspositionTable::new(mb);
                        }
                    } else if name.eq_ignore_ascii_case("Threads") {
                        if let Ok(t) = val.parse::<usize>() {
                            threads = t.clamp(1, 16);
                            while worker_states.len() < threads.saturating_sub(1) {
                                worker_states.push(SearchState::new());
                            }
                        }
                    } else if name.eq_ignore_ascii_case("AvoidMoves") {
                        avoid_moves = val
                            .split(|c: char| c == ',' || c.is_whitespace())
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect();
                    } else if name.eq_ignore_ascii_case("StrictAvoid") {
                        strict_avoid = val.eq_ignore_ascii_case("true");
                    }
                }
            }
            "position" => {
                board = parse_position(&trimmed);
            }
            "go" => {
                stop.store(false, Ordering::Release);
                let mut limits = parse_go(&trimmed, threads);
                limits.avoid_moves = avoid_moves.clone();
                limits.strict_avoid = strict_avoid;
                let res = search_position_smp(
                    &mut board,
                    &tt,
                    &mut state,
                    &mut worker_states,
                    &limits,
                    stop.clone(),
                    |info| {
                        let _ = writeln!(out, "{info}");
                        let _ = out.flush();
                    },
                );
                let think_json = format_human_think_json(&res);
                let _ = writeln!(out, "info string HUMAN_THINK {think_json}");
                let _ = writeln!(out, "bestmove {}", res.best_move.to_uci());
                let _ = out.flush();
            }
            "stop" => {
                stop.store(true, Ordering::Release);
            }
            "quit" => {
                stop.store(true, Ordering::Release);
                break;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use movegen::generate_legal_moves;
    use types::Move;

    fn perft(board: &mut Board, depth: i32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let moves = generate_legal_moves(board, false);
        if depth == 1 {
            return moves.len as u64;
        }
        let mut nodes = 0u64;
        for &mv in moves.as_slice() {
            board.make_move(mv);
            nodes += perft(board, depth - 1);
            board.unmake_move();
        }
        nodes
    }

    #[test]
    fn test_perft_startpos() {
        let mut board = Board::startpos();
        assert_eq!(perft(&mut board, 1), 20);
        assert_eq!(perft(&mut board, 2), 400);
        assert_eq!(perft(&mut board, 3), 8902);
        assert_eq!(perft(&mut board, 4), 197281);
    }

    #[test]
    fn test_perft_kiwipete() {
        let mut board = Board::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        assert_eq!(perft(&mut board, 1), 48);
        assert_eq!(perft(&mut board, 2), 2039);
        assert_eq!(perft(&mut board, 3), 97862);
    }

    #[test]
    fn test_perft_promotions_and_ep() {
        let mut board = Board::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap();
        assert_eq!(perft(&mut board, 1), 14);
        assert_eq!(perft(&mut board, 2), 191);
        assert_eq!(perft(&mut board, 3), 2812);
    }

    #[test]
    fn test_magic_bitboards_vs_slow_rays() {
        bitboard::init();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let occ = seed & (seed.rotate_left(17));
            for sq in 0..64u8 {
                assert_eq!(
                    bitboard::rook_attacks(sq, occ),
                    bitboard::slow_rook_attacks(sq as usize, occ),
                    "rook mismatch sq={sq} occ={occ:#x}"
                );
                assert_eq!(
                    bitboard::bishop_attacks(sq, occ),
                    bitboard::slow_bishop_attacks(sq as usize, occ),
                    "bishop mismatch sq={sq} occ={occ:#x}"
                );
            }
        }
    }

    #[test]
    fn test_incremental_eval_and_is_legal_exact() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        let mut pt = eval::PawnTable::new();
        for fen in fens {
            let mut board = Board::from_fen(fen).unwrap();
            let legal = generate_legal_moves(&board, false);
            for &mv in legal.as_slice() {
                assert!(
                    board.is_legal(mv),
                    "is_legal returned false for legal move {} on {fen}",
                    mv.to_uci()
                );
                board.make_move(mv);
                assert_eq!(
                    (
                        board.psqt_mg,
                        board.psqt_eg,
                        board.phase_raw,
                        board.mat_std,
                        board.non_pawn_hash
                    ),
                    board.compute_eval_state()
                );
                assert_eq!(eval::evaluate(&board), eval::evaluate_fast(&board, &mut pt));
                board.unmake_move();
                assert_eq!(
                    (
                        board.psqt_mg,
                        board.psqt_eg,
                        board.phase_raw,
                        board.mat_std,
                        board.non_pawn_hash
                    ),
                    board.compute_eval_state()
                );
            }
            // Spot-check invalid moves rejected by is_legal
            assert!(!board.is_legal(Move::NONE));
            let legal_set: Vec<Move> = legal.as_slice().to_vec();
            for from in [0u8, 4, 12, 28, 60] {
                for to in [0u8, 6, 20, 28, 55, 62] {
                    let cand = Move::new(from, to, 0, 0);
                    assert_eq!(
                        board.is_legal(cand),
                        legal_set.contains(&cand),
                        "is_legal mismatch for {} on {fen}",
                        cand.to_uci()
                    );
                }
            }
        }
    }

    #[test]
    fn test_lockless_tt_concurrent() {
        let tt = Arc::new(TranspositionTable::new(4));
        tt.new_search();
        std::thread::scope(|s| {
            for t in 0..4u64 {
                let tt_ref = Arc::clone(&tt);
                s.spawn(move || {
                    for i in 1..2000u64 {
                        let hash = (i.wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (t << 48);
                        let mv = Move::new((i % 64) as u8, ((i + 7) % 64) as u8, 0, 0);
                        tt_ref.store(hash, mv, (i % 500) as i32 - 250, 42, (i % 12) as i16, 0, 2);
                        if let Some((got_mv, _, got_eval, _, _)) = tt_ref.probe(hash, 2) {
                            assert_eq!(got_eval, 42);
                            assert!(!got_mv.is_none());
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn test_lazy_smp_4_threads_and_clean_stop() {
        let mut board = Board::from_fen(
            "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 9",
        )
        .unwrap();
        let tt = TranspositionTable::new(16);
        let mut state = SearchState::new();
        let mut worker_states: Vec<SearchState> = (0..3).map(|_| SearchState::new()).collect();
        let limits = SearchLimits {
            movetime_ms: None,
            infinite: true,
            threads: 4,
            ..Default::default()
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stop_trigger = Arc::clone(&stop);
        let killer = thread::spawn(move || {
            thread::sleep(std::time::Duration::from_millis(120));
            stop_trigger.store(true, Ordering::Release);
        });
        let t0 = std::time::Instant::now();
        let res = search_position_smp(
            &mut board,
            &tt,
            &mut state,
            &mut worker_states,
            &limits,
            stop,
            |_| {},
        );
        killer.join().unwrap();
        let elapsed = t0.elapsed().as_millis();
        assert!(elapsed < 1000, "Lazy SMP stop took too long: {elapsed}ms");
        assert!(board.is_legal(res.best_move));
        assert!(res.depth >= 4);
    }

    #[test]
    fn test_endgame_ocb_and_kbn_mopup() {
        // Opposite-colored bishops + 2 pawns vs 1 pawn should be scaled down toward drawishness
        let ocb = Board::from_fen("8/5pk1/8/8/8/2B5/4PPK1/3b4 w - - 0 1").unwrap();
        let ocb_eval = eval::evaluate(&ocb);
        assert!(
            ocb_eval.abs() < 150,
            "OCB +1 pawn should be scaled down, got {ocb_eval}"
        );

        // K+B(dark)+N vs K: enemy king in dark corner a1 should score much higher for White than enemy king in center e4
        let kbn_corner = Board::from_fen("8/8/8/8/8/2K5/3NB3/k7 w - - 0 1").unwrap();
        let kbn_center = Board::from_fen("8/8/8/8/4k3/2K5/3NB3/8 w - - 0 1").unwrap();
        assert!(eval::evaluate(&kbn_corner) > eval::evaluate(&kbn_center));
    }

    #[test]
    fn test_correction_history_and_probcut_sanity() {
        // Tactical position with depth >= 6 (exercises ProbCut + correction history + staged move picking)
        // White to move: winning sacrifice or clean tactical shot (e.g. Fried Liver / Bxh7+ Greek Gift or clean win)
        // Here White has 1. Rxd5! winning a piece/queen tactic cleanly
        let mut board = Board::from_fen(
            "r2q1rk1/ppp2ppp/2n1bn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10",
        )
        .unwrap();
        let tt = TranspositionTable::new(16);
        let mut state = SearchState::new();
        let limits = SearchLimits {
            movetime_ms: None,
            max_depth: 7,
            threads: 2,
            ..Default::default()
        };
        let stop = Arc::new(AtomicBool::new(false));
        let res = search_position(&mut board, &tt, &mut state, &limits, stop, |_| {});
        assert!(board.is_legal(res.best_move));
        assert!(res.depth >= 7);
        assert!(
            state.pawn_corr.iter().any(|&v| v != 0) || state.non_pawn_corr.iter().any(|&v| v != 0),
            "Correction history should be populated after depth 7 search"
        );
    }

    #[test]
    fn test_mate_in_2() {
        let mut board = Board::from_fen(
            "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1",
        )
        .unwrap();
        let tt = TranspositionTable::new(16);
        let mut state = SearchState::new();
        let limits = SearchLimits {
            movetime_ms: None,
            max_depth: 5,
            ..Default::default()
        };
        let stop = Arc::new(AtomicBool::new(false));
        let res = search_position(&mut board, &tt, &mut state, &limits, stop, |_| {});
        assert_eq!(res.best_move.to_uci(), "d5f6");
        assert_eq!(res.is_mate, Some(2));
    }

    #[test]
    fn test_captures_hanging_queen() {
        let mut board = Board::from_fen(
            "r1b1kbnr/ppp2ppp/2n5/3q4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 4",
        )
        .unwrap();
        let tt = TranspositionTable::new(16);
        let mut state = SearchState::new();
        let limits = SearchLimits {
            movetime_ms: None,
            max_depth: 4,
            ..Default::default()
        };
        let stop = Arc::new(AtomicBool::new(false));
        let res = search_position(&mut board, &tt, &mut state, &limits, stop, |_| {});
        assert_eq!(res.best_move.to_uci(), "c3d5");
    }

    #[test]
    fn test_contempt_avoids_repetition_when_ahead() {
        let mut board = parse_position(
            "position fen 6k1/5p2/6p1/P7/8/8/5R2/6K1 w - - 0 1 moves g1h1 g8f8 h1g1 f8g8 g1h1 g8f8 h1g1 f8g8",
        );
        let tt = TranspositionTable::new(16);
        let mut state = SearchState::new();
        let limits = SearchLimits {
            movetime_ms: None,
            max_depth: 6,
            ..Default::default()
        };
        let stop = Arc::new(AtomicBool::new(false));
        let res = search_position(&mut board, &tt, &mut state, &limits, stop, |_| {});
        assert_ne!(
            res.best_move.to_uci(),
            "g1h1",
            "Winning side should avoid 3-fold repetition"
        );
        assert!(res.score_cp > 400);
    }

    #[test]
    fn test_see_accuracy_and_xray() {
        let b1 = Board::from_fen("4k3/5pp1/4p3/8/2B5/8/8/4K3 w - - 0 1").unwrap();
        let mv_bad = parse_uci_move(&b1, "c4e6").unwrap();
        assert!(
            b1.see(mv_bad) < -200,
            "Bxe6 into pawn should have negative SEE, got {}",
            b1.see(mv_bad)
        );

        let b2 = Board::from_fen("4k3/2n5/8/3r4/8/8/3R4/3RK3 w - - 0 1").unwrap();
        let mv_good = parse_uci_move(&b2, "d2d5").unwrap();
        assert_eq!(
            b2.see(mv_good),
            320,
            "Battery Rxd5 Nxd5 Rxd5 should net +320cp, got {}",
            b2.see(mv_good)
        );
    }

    #[test]
    fn test_contempt_seeks_draw_when_behind() {
        let mut board = parse_position(
            "position fen 6k1/5p2/6p1/8/8/8/5r2/6K1 w - - 0 1 moves g1h1 g8f8 h1g1 f8g8 g1h1 g8f8 h1g1 f8g8",
        );
        let tt = TranspositionTable::new(16);
        let mut state = SearchState::new();
        let limits = SearchLimits {
            movetime_ms: None,
            max_depth: 5,
            ..Default::default()
        };
        let stop = Arc::new(AtomicBool::new(false));
        let res = search_position(&mut board, &tt, &mut state, &limits, stop, |_| {});
        assert_eq!(
            res.best_move.to_uci(),
            "g1h1",
            "Clearly losing side should claim 3-fold repetition draw"
        );
        assert!(
            res.score_cp > 0,
            "Draw score when behind should be positive, got {}",
            res.score_cp
        );
    }

    #[test]
    fn test_passed_pawn_race_and_pawn_table_consistency() {
        let b_unstoppable = Board::from_fen("7k/8/P7/8/8/8/8/4K3 w - - 0 1").unwrap();
        let b_stopped = Board::from_fen("8/2k5/P7/8/8/8/8/4K3 w - - 0 1").unwrap();
        let mut pt = eval::PawnTable::new();
        let s1 = eval::evaluate(&b_unstoppable);
        let s1_fast = eval::evaluate_fast(&b_unstoppable, &mut pt);
        assert_eq!(
            s1, s1_fast,
            "evaluate and evaluate_fast must match identically"
        );
        let s2 = eval::evaluate(&b_stopped);
        assert!(
            s1 > s2 + 350,
            "Unstoppable passer ({s1}) should score much higher than caught passer ({s2})"
        );
    }

    #[test]
    fn test_king_safety_pawn_shield() {
        let intact =
            Board::from_fen("r2q1rk1/ppp2ppp/2n5/3p4/3P4/2N5/PPP2PPP/R2Q1RK1 w - - 0 1").unwrap();
        let torn =
            Board::from_fen("r2q1rk1/ppp2ppp/2n5/3p4/3P4/2N5/PPP5/R2Q1RK1 w - - 0 1").unwrap();
        assert!(
            eval::evaluate(&intact) > eval::evaluate(&torn) + 250,
            "Intact king pawn shield should outscore torn shield"
        );
    }

    #[test]
    fn test_tactical_fork_and_candidate_coherence() {
        let mut board = Board::from_fen("4r1k1/3q1p1p/8/3N4/8/8/5PPP/6K1 w - - 0 1").unwrap();
        let tt = TranspositionTable::new(16);
        let mut state = SearchState::new();
        let limits = SearchLimits {
            movetime_ms: None,
            max_depth: 5,
            ..Default::default()
        };
        let stop = Arc::new(AtomicBool::new(false));
        let res = search_position(&mut board, &tt, &mut state, &limits, stop, |_| {});
        assert_eq!(res.best_move.to_uci(), "d5f6", "Should find royal fork Nf6+");
        assert!(res.candidates.len() >= 2);
        for w in res.candidates.windows(2) {
            assert!(
                w[0].score_cp >= w[1].score_cp,
                "Candidates must be coherently ordered: {} ({}) < {} ({})",
                w[0].uci,
                w[0].score_cp,
                w[1].uci,
                w[1].score_cp
            );
        }
    }
}
