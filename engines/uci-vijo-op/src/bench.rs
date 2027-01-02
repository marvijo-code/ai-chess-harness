//! Fixed-depth searches on fixed positions. The node total is a fingerprint of
//! the search: it changes only when playing behaviour changes.

use std::time::Instant;

use crate::board::Board;
use crate::uci::Engine;

const DEPTH: i32 = 13;

const POSITIONS: [&str; 14] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "rnbqk2r/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP3PPP/R1BQKB1R b KQkq - 2 5",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 4 8",
    "2r2rk1/1bqnbppp/pp1ppn2/8/2PNP3/1PN1B3/P3BPPP/2RQ1RK1 w - - 0 14",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "3r2k1/pp3ppp/2p1b3/4P3/1P2qP2/P1Q1B3/6PP/2R3K1 b - - 1 27",
    "8/5pk1/4p1p1/3pP2p/1r1P1P1P/5KP1/R7/8 w - - 2 41",
    "6k1/5p2/6p1/8/7p/8/6PP/6K1 b - - 0 1",
    "8/8/1p1k4/p1p2p2/P1P2P2/1P1K4/8/8 w - - 0 1",
    "2kr3r/ppp2ppp/2n1b3/2b1P3/5B2/2N2N2/PPP2PPP/2KR1B1R w - - 5 11",
    "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1",
];

pub fn run() {
    let mut engine = Engine::new();
    let start = Instant::now();
    let mut total = 0;
    for fen in POSITIONS {
        let board = Board::from_fen(fen).expect("bench position");
        let nodes = engine.bench_one(&board, DEPTH);
        println!("{nodes:>9}  {fen}");
        total += nodes;
    }
    let ms = start.elapsed().as_millis().max(1) as u64;
    println!("time {ms} ms");
    println!("{total} nodes {} nps", total * 1000 / ms);
}
