//! uci-vijo-op: a small original UCI chess engine.

mod attacks;
mod bench;
mod board;
#[cfg(feature = "lab")]
mod lab;
mod judge;
mod knobs;
mod weights;
mod eval;
mod history;
mod magics;
mod movegen;
mod nnue;
mod picker;
mod reductions;
mod rng;
mod search;
mod see;
mod selftest;
mod tt;
mod types;
mod uci;
mod zobrist;

use std::process::ExitCode;

fn perft_command(args: &[String]) -> Result<(), String> {
    let depth = args.first().and_then(|d| d.parse().ok()).ok_or("usage: perft <depth> [fen]")?;
    let fen = if args.len() > 1 { args[1..].join(" ") } else { board::START_FEN.to_string() };
    let root = board::Board::from_fen(&fen)?;
    let start = std::time::Instant::now();
    let total = movegen::perft(&root, depth);
    let ms = start.elapsed().as_millis().max(1) as u64;
    println!("perft {depth} = {total}  ({ms} ms, {} nps)", total * 1000 / ms);
    Ok(())
}

fn main() -> ExitCode {
    attacks::init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None => uci::Engine::new().repl(),
        Some("bench") => bench::run(),
        Some("selftest") => {
            if !selftest::run(args.get(1).map(String::as_str)) {
                return ExitCode::FAILURE;
            }
        }
        Some("perft") => {
            if let Err(e) = perft_command(&args[1..]) {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        }
        #[cfg(feature = "lab")]
        Some("lab") => {
            if !lab::run(&args[1..]) {
                eprintln!("usage: lab gen | fit | match, see lab.rs");
                return ExitCode::FAILURE;
            }
        }
        Some(other) => {
            eprintln!("unknown command {other}; use bench, perft, selftest, or no argument for UCI");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}
