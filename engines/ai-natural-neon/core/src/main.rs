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
use std::sync::Arc;

use board::Board;
use movegen::parse_uci_move;
use search::{search_position, SearchLimits, SearchResult};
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

fn parse_go(line: &str) -> SearchLimits {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let mut limits = SearchLimits {
        movetime_ms: None,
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
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    let mut board = Board::startpos();
    let mut tt = TranspositionTable::new(64);
    let mut avoid_moves: Vec<String> = Vec::new();
    let mut strict_avoid = false;
    let stop = Arc::new(AtomicBool::new(false));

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
        match first {
            "uci" => {
                let _ = writeln!(out, "id name ai_natural_neon");
                let _ = writeln!(out, "id author Marvijo + Gemini 4 Neon");
                let _ = writeln!(out, "option name Hash type spin default 64 min 1 max 2048");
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
                board = Board::startpos();
                avoid_moves.clear();
                strict_avoid = false;
            }
            "setoption" => {
                // Format: setoption name <Name> value <Value>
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
                board = parse_position(trimmed);
            }
            "go" => {
                stop.store(false, Ordering::Relaxed);
                let mut limits = parse_go(trimmed);
                limits.avoid_moves = avoid_moves.clone();
                limits.strict_avoid = strict_avoid;
                let res = search_position(&mut board, &mut tt, &limits, stop.clone(), |info| {
                    let _ = writeln!(out, "{info}");
                    let _ = out.flush();
                });
                let think_json = format_human_think_json(&res);
                let _ = writeln!(out, "info string HUMAN_THINK {think_json}");
                let _ = writeln!(out, "bestmove {}", res.best_move.to_uci());
                let _ = out.flush();
            }
            "stop" => {
                stop.store(true, Ordering::Relaxed);
            }
            "quit" => {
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
    fn test_mate_in_2() {
        // White to move, Qa6+ or similar forced mate in 2:
        // Classic mate in 2: 2bqkbn1/2pppp2/np2N3/r3P1p1/p2N2B1/5Q2/PPPPKPP1/RNB2r2 w - - 0 1 -> let's use a crisp verified mate-in-2:
        // White: Kg1, Qf3, Bc4; Black: Kg8, pawns f7, g7, h7, rook a8 -> Qxf7+ Kh8 Qf8# (or 1. Qxf7+ Kh8 2. Qxg7#? Wait: a8 rook doesn't cover f8! Let's use:
        // "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 0" (Legal's mate! 1. Nf6+ gxf6 2. Bxf7#)
        let mut board = Board::from_fen(
            "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1",
        )
        .unwrap();
        let mut tt = TranspositionTable::new(16);
        let limits = SearchLimits {
            movetime_ms: None,
            max_depth: 5,
            ..Default::default()
        };
        let stop = Arc::new(AtomicBool::new(false));
        let res = search_position(&mut board, &mut tt, &limits, stop, |_| {});
        assert_eq!(res.best_move.to_uci(), "d5f6");
        assert_eq!(res.is_mate, Some(2));
    }

    #[test]
    fn test_captures_hanging_queen() {
        // White to move, black queen on d5 is completely undefended, white knight on c3 can capture it
        let mut board = Board::from_fen(
            "r1b1kbnr/ppp2ppp/2n5/3q4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 4",
        )
        .unwrap();
        let mut tt = TranspositionTable::new(16);
        let limits = SearchLimits {
            movetime_ms: None,
            max_depth: 4,
            ..Default::default()
        };
        let stop = Arc::new(AtomicBool::new(false));
        let res = search_position(&mut board, &mut tt, &limits, stop, |_| {});
        assert_eq!(res.best_move.to_uci(), "c3d5");
    }
}
