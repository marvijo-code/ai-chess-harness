//! Built-in proof: move generation counts, hash keys, and the network's
//! incremental sums against a full rebuild.

use std::sync::Arc;

use crate::board::{Board, START_FEN};
use crate::eval::{embedded_net, Evaluator};
use crate::movegen::{legal_moves, perft};
use crate::nnue::{Network, NET_BYTES};
use crate::rng::Rng;
use crate::types::*;

const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

const COUNTS: [(&str, u32, u64); 6] = [
    (START_FEN, 5, 4_865_609),
    (KIWIPETE, 4, 4_085_603),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11_030_083),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15_833_292),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2_103_487),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3_894_594),
];

/// A net with random weights. `span` limits the output weights.
fn random_net(rng: &mut Rng, span: u64) -> Arc<Network> {
    let output_from = NET_BYTES / 2 - 8 - 8 * 512;
    let mut bytes = Vec::with_capacity(NET_BYTES);
    for i in 0..NET_BYTES / 2 {
        let span = if i >= output_from { span } else { 120 };
        let w = (rng.next() % (2 * span + 1)) as i64 - span as i64;
        bytes.extend_from_slice(&(w as i16).to_le_bytes());
    }
    Arc::from(Network::from_bytes(&bytes).expect("size is right"))
}

/// Random games with take-backs. Returns the number of positions compared.
fn random_games(net: &Arc<Network>, rng: &mut Rng, games: usize) -> Result<u64, String> {
    let mut checked = 0;
    let mut ev = Evaluator::new();
    ev.set_net(Some(net.clone()));
    for game in 0..games {
        let root = Board::from_fen(if game % 2 == 0 { START_FEN } else { KIWIPETE })?;
        ev.reset(&root);
        let mut line = vec![root];
        for _ in 0..240 {
            let b = *line.last().unwrap();
            let list = legal_moves(&b);
            let moves = list.as_slice();
            let back = rng.below(5) == 0 && line.len() > 1;
            if back || moves.is_empty() || line.len() > MAX_PLY {
                if line.len() == 1 {
                    break;
                }
                line.pop();
                ev.pop();
            } else if !b.in_check() && rng.below(12) == 0 {
                ev.push(&b, Move::NONE);
                line.push(b.make_null());
            } else {
                let m = moves[rng.below(moves.len())];
                ev.push(&b, m);
                line.push(b.make(m));
            }
            let b = line.last().unwrap();
            if b.keys_from_scratch() != (b.key, b.pawn_key, b.side_keys) {
                return Err(format!("hash keys differ at {}", b.fen()));
            }
            let again = Board::from_fen(&b.fen())?;
            if again.key != b.key || again.checkers != b.checkers {
                return Err(format!("FEN round trip differs at {}", b.fen()));
            }
            // Skip some plies, so updates over several moves are covered too.
            if rng.below(3) > 0 {
                let want = net.evaluate_reference(b).clamp(-MATE_BOUND + 1, MATE_BOUND - 1);
                let got = ev.evaluate(b);
                if got != want {
                    return Err(format!("net {got} but rebuild {want} at {}", b.fen()));
                }
                checked += 1;
            }
        }
    }
    Ok(checked)
}

/// Checks the trainer's list `reference.txt` in `dir`: each line holds a FEN
/// and, last, the expected evaluation. Lines starting with # are notes.
fn reference_file(dir: &str) -> Result<Option<usize>, String> {
    let Ok(text) = std::fs::read_to_string(format!("{dir}/reference.txt")) else { return Ok(None) };
    let net = match std::fs::read(format!("{dir}/vijo-op.nnue")) {
        Ok(data) => Arc::from(Network::from_bytes(&data)?),
        Err(_) => embedded_net().ok_or("reference.txt is there but no net to check")?,
    };
    let mut count = 0;
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let words: Vec<&str> = line.split([' ', '\t', '|', ';', ',']).filter(|w| !w.is_empty()).collect();
        let (last, rest) = words.split_last().ok_or("empty line")?;
        let want: i32 = last.parse().map_err(|_| format!("no evaluation at the end of: {line}"))?;
        let b = Board::from_fen(&rest[..rest.len().min(6)].join(" "))?;
        let mut ev = Evaluator::new();
        ev.set_net(Some(net.clone()));
        ev.reset(&b);
        let (fast, slow) = (ev.evaluate(&b), net.evaluate_reference(&b));
        if fast != want || slow != want {
            return Err(format!("expected {want}, got {fast} (rebuild {slow}) at {}", b.fen()));
        }
        count += 1;
    }
    Ok(Some(count))
}

/// The same position with the colours swapped must get the same judgement.
fn mirrored(b: &Board) -> Result<Board, String> {
    let fen = b.fen();
    let p: Vec<&str> = fen.split(' ').collect();
    let swap = |s: &str| -> String {
        s.chars().map(|c| if c.is_lowercase() { c.to_ascii_uppercase() } else { c.to_ascii_lowercase() }).collect()
    };
    let rows: Vec<String> = p[0].split('/').rev().map(swap).collect();
    let stm = if p[1] == "w" { "b" } else { "w" };
    Board::from_fen(&format!("{} {stm} {} - {} {}", rows.join("/"), swap(p[2]), p[4], p[5]))
}

fn fair_judgement(rng: &mut Rng, games: usize) -> Result<u64, String> {
    let mut checked = 0;
    for _ in 0..games {
        let mut b = Board::from_fen(START_FEN)?;
        for _ in 0..160 {
            let list = legal_moves(&b);
            if list.as_slice().is_empty() {
                break;
            }
            b = b.make(list.as_slice()[rng.below(list.as_slice().len())]);
            let (a, z) = (crate::judge::evaluate(&b), crate::judge::evaluate(&mirrored(&b)?));
            if a != z {
                return Err(format!("judgement {a} but mirrored {z} at {}", b.fen()));
            }
            checked += 1;
        }
    }
    Ok(checked)
}

fn checks(net_dir: &str) -> Result<(), String> {
    println!("judgement equal for both colours on {} positions", fair_judgement(&mut Rng(99), 200)?);
    for (fen, depth, want) in COUNTS {
        let got = perft(&Board::from_fen(fen)?, depth);
        if got != want {
            return Err(format!("perft {depth} gives {got}, not {want}: {fen}"));
        }
        println!("ok perft {depth} = {got}  {fen}");
    }
    let mut rng = Rng(2026);
    for (name, span) in [("small", 128), ("large", 3000)] {
        let net = random_net(&mut rng, span);
        let n = random_games(&net, &mut rng, 200)?;
        println!("ok net ({name} output weights): incremental == rebuild on {n} positions");
    }
    match reference_file(net_dir)? {
        Some(n) => println!("ok net matches the trainer on {n} reference positions"),
        None => println!("skipped: no reference.txt in {net_dir}"),
    }
    Ok(())
}

/// Returns true when everything holds. `net_dir` is where the net and its
/// reference values are, by default the crate's own net folder.
pub fn run(net_dir: Option<&str>) -> bool {
    match checks(net_dir.unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/net"))) {
        Ok(()) => println!("selftest passed"),
        Err(e) => {
            println!("selftest FAILED: {e}");
            return false;
        }
    }
    true
}
