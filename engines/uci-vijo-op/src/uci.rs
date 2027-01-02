//! UCI protocol. The search runs on its own thread, so `stop`, `isready` and
//! `quit` are answered at any time.

use std::io::BufRead;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::board::{Board, START_FEN};
use crate::eval::{embedded_net, Evaluator};
use crate::movegen::{parse_move, perft};
use crate::nnue::Network;
use crate::reason::{Mind, Parts};
use crate::search::{Limits, Outcome, Shared, Worker};
use crate::tt::Table;
use crate::types::*;

pub const NAME: &str = concat!("uci-vijo-op ", env!("CARGO_PKG_VERSION"));
const STACK: usize = 32 << 20;
const MAX_HASH: usize = 4096;
const MAX_THREADS: usize = 64;

pub struct Engine {
    shared: Arc<Shared>,
    workers: Vec<Worker>,
    /// The reason engine. Away while it thinks.
    mind: Option<Box<Mind>>,
    /// Off: play with the old search instead, for comparison.
    reasons: bool,
    running: Option<JoinHandle<(Vec<Worker>, Option<Box<Mind>>)>>,
    net: Option<Arc<Network>>,
    use_net: bool,
    threads: usize,
    overhead: u64,
    board: Board,
    past: Vec<u64>,
    /// The running search has no limit of its own.
    endless: bool,
}

fn new_shared(mb: usize) -> Arc<Shared> {
    Arc::new(Shared { table: Table::new(mb), stop: AtomicBool::new(false), nodes: AtomicU64::new(0) })
}

/// Runs all workers on one position; the first one decides the move.
fn run(workers: &mut [Worker], shared: &Shared, root: &Board, past: &[u64], limits: &Limits, start: Instant, info: bool) -> Outcome {
    let (first, rest) = workers.split_first_mut().expect("at least one worker");
    std::thread::scope(|scope| {
        for w in rest {
            let depth = Limits { depth: limits.depth, ..Limits::default() };
            std::thread::Builder::new()
                .stack_size(STACK)
                .spawn_scoped(scope, move || w.think(root, past, depth, start, false))
                .expect("start search thread");
        }
        let out = first.think(root, past, limits.clone(), start, info);
        // An infinite search must not answer before it is told to.
        while info && is_endless(limits) && !shared.stop.load(Relaxed) {
            std::thread::sleep(Duration::from_millis(5));
        }
        shared.stop.store(true, Relaxed);
        out
    })
}

fn is_endless(l: &Limits) -> bool {
    l.depth.is_none() && l.nodes.is_none() && l.hard.is_none()
}

impl Engine {
    pub fn new() -> Engine {
        let net = embedded_net();
        let shared = new_shared(16);
        let mut e = Engine {
            mind: Some(Box::new(Mind::new(shared.clone()))),
            reasons: true,
            shared,
            workers: Vec::new(),
            running: None,
            use_net: net.is_some(),
            net,
            threads: 1,
            overhead: 20,
            board: Board::from_fen(START_FEN).expect("start position"),
            past: Vec::new(),
            endless: false,
        };
        e.build_workers();
        e
    }

    fn build_workers(&mut self) {
        self.workers = (0..self.threads).map(|i| Worker::new(self.shared.clone(), i == 0)).collect();
        self.apply_net();
    }

    fn apply_net(&mut self) {
        let net = if self.use_net { self.net.clone() } else { None };
        for w in &mut self.workers {
            w.eval.set_net(net.clone());
        }
    }

    /// Waits until the current search has printed its move.
    fn wait(&mut self) {
        if let Some(handle) = self.running.take() {
            (self.workers, self.mind) = handle.join().expect("search thread");
        }
    }
    fn halt(&mut self) {
        self.shared.stop.store(true, Relaxed);
        self.wait();
    }

    fn new_game(&mut self) {
        self.shared.table.clear();
        self.workers.iter_mut().for_each(Worker::clear);
        if let Some(mind) = &mut self.mind {
            mind.clear();
        }
    }

    fn identify(&self) {
        println!("id name {NAME}");
        println!("id author Marvijo");
        println!("option name Hash type spin default 16 min 1 max {MAX_HASH}");
        println!("option name Threads type spin default 1 min 1 max {MAX_THREADS}");
        println!("option name Clear Hash type button");
        println!("option name Move Overhead type spin default 20 min 0 max 5000");
        println!("option name UseNNUE type check default {}", embedded_net().is_some());
        println!("option name EvalFile type string default <empty>");
        println!("option name Reasons type check default true");
        for name in Parts::NAMES {
            println!("option name {name} type check default true");
        }
        println!("uciok");
    }

    fn set_option(&mut self, line: &str) {
        let Some((_, rest)) = line.split_once("name ") else { return };
        let (name, value) = rest.split_once(" value").unwrap_or((rest, ""));
        let value = value.trim();
        match name.trim().to_ascii_lowercase().as_str() {
            "hash" => {
                if let Ok(mb) = value.parse::<usize>() {
                    self.shared = new_shared(mb.clamp(1, MAX_HASH));
                    for w in &mut self.workers {
                        w.set_shared(self.shared.clone());
                    }
                    if let Some(mind) = &mut self.mind {
                        mind.set_shared(self.shared.clone());
                    }
                }
            }
            "threads" => {
                if let Ok(n) = value.parse::<usize>() {
                    self.threads = n.clamp(1, MAX_THREADS);
                    self.build_workers();
                }
            }
            "clear hash" => self.new_game(),
            "move overhead" => self.overhead = value.parse().unwrap_or(self.overhead).min(5000),
            "usennue" => {
                self.use_net = value.eq_ignore_ascii_case("true");
                if self.use_net && self.net.is_none() {
                    println!("info string no net loaded, using the hand-written evaluation");
                }
                self.apply_net();
                self.new_game();
            }
            "evalfile" => {
                if value.is_empty() || value == "<empty>" {
                    self.net = embedded_net();
                    self.use_net = self.net.is_some();
                } else {
                    let loaded = std::fs::read(value).map_err(|e| e.to_string()).and_then(|d| Network::from_bytes(&d));
                    match loaded {
                        Ok(net) => {
                            self.net = Some(Arc::from(net));
                            self.use_net = true;
                            println!("info string net loaded from {value}");
                        }
                        Err(e) => println!("info string error: net {value} not loaded: {e}"),
                    }
                }
                self.apply_net();
                self.new_game();
            }
            "reasons" => self.reasons = value.eq_ignore_ascii_case("true"),
            other => match self.mind.as_mut().and_then(|m| m.parts.get(other)) {
                Some(part) => *part = value.eq_ignore_ascii_case("true"),
                None => println!("info string unknown option {other}"),
            },
        }
    }

    fn set_position(&mut self, args: &str) -> Result<(), String> {
        let (setup, moves) = args.split_once("moves").unwrap_or((args, ""));
        let setup = setup.trim();
        let mut board = if setup.starts_with("startpos") {
            Board::from_fen(START_FEN)?
        } else {
            Board::from_fen(setup.strip_prefix("fen").ok_or("expected startpos or fen")?)?
        };
        let mut past = Vec::new();
        for text in moves.split_whitespace() {
            let m = parse_move(&board, text).ok_or(format!("illegal move {text} in {}", board.fen()))?;
            past.push(board.key);
            board = board.make(m);
        }
        self.board = board;
        self.past = past;
        Ok(())
    }

    fn parse_limits(&self, args: &str) -> Limits {
        let words: Vec<&str> = args.split_whitespace().collect();
        let number = |name: &str| -> Option<i64> {
            let i = words.iter().position(|w| *w == name)?;
            words.get(i + 1)?.parse().ok()
        };
        let mut l = Limits {
            depth: number("depth").map(|d| d.clamp(1, 1000) as i32),
            nodes: number("nodes").map(|n| n.max(1) as u64),
            ..Limits::default()
        };
        let keep = self.overhead as i64;
        if let Some(t) = number("movetime") {
            l.hard = Some(Duration::from_millis((t - keep).max(1) as u64));
        }
        let (time, inc) = if self.board.us() == WHITE { ("wtime", "winc") } else { ("btime", "binc") };
        if let Some(left) = number(time) {
            let left = (left - keep).max(1) as f64;
            let inc = number(inc).unwrap_or(0).max(0) as f64;
            let moves = number("movestogo").unwrap_or(24).clamp(1, 24) as f64;
            let soft = (left / moves + inc * 0.7).min(left * 0.5);
            let hard = (soft * 3.5).min(left * 0.6);
            l.soft = Some(Duration::from_micros((soft * 800.0) as u64));
            l.hard = Some(Duration::from_micros((hard.max(1.0) * 1000.0) as u64));
        }
        l
    }

    fn go(&mut self, args: &str) {
        let start = Instant::now();
        let words: Vec<&str> = args.split_whitespace().collect();
        if words.first() == Some(&"perft") {
            let depth = words.get(1).and_then(|d| d.parse().ok()).unwrap_or(1);
            println!("info string perft {depth} {}", perft(&self.board, depth));
            return;
        }
        let limits = self.parse_limits(args);
        self.endless = is_endless(&limits);
        self.shared.stop.store(false, Relaxed);
        self.shared.nodes.store(0, Relaxed);
        self.shared.table.next_search();
        let mut workers = std::mem::take(&mut self.workers);
        let mut mind = self.mind.take();
        let reasons = self.reasons;
        let (shared, board, past) = (self.shared.clone(), self.board, self.past.clone());
        let handle = std::thread::Builder::new()
            .stack_size(STACK)
            .spawn(move || {
                let out = match &mut mind {
                    Some(mind) if reasons => {
                        let out = mind.think(&board, &past, limits.clone(), start, true);
                        // An infinite search must not answer before it is told to.
                        while is_endless(&limits) && !shared.stop.load(Relaxed) {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        out
                    }
                    _ => run(&mut workers, &shared, &board, &past, &limits, start, true),
                };
                let ms = start.elapsed().as_millis().max(1) as u64;
                if out.best == Move::NONE {
                    println!("info depth 0 score {}", if board.in_check() { "mate 0" } else { "cp 0" });
                }
                println!("info nodes {} nps {} time {ms}", out.nodes, out.nodes * 1000 / ms);
                if out.ponder != Move::NONE {
                    println!("bestmove {} ponder {}", out.best.uci(), out.ponder.uci());
                } else {
                    println!("bestmove {}", out.best.uci());
                }
                (workers, mind)
            })
            .expect("start search thread");
        self.running = Some(handle);
    }

    /// One fixed-depth search on a clean state, for `bench`.
    pub fn bench_one(&mut self, board: &Board, depth: i32) -> u64 {
        self.new_game();
        self.shared.stop.store(false, Relaxed);
        self.shared.nodes.store(0, Relaxed);
        let limits = Limits { depth: Some(depth), ..Limits::default() };
        let shared = self.shared.clone();
        run(&mut self.workers, &shared, board, &[], &limits, Instant::now(), false).nodes
    }

    pub fn repl(&mut self) {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            let line = line.trim();
            let (command, args) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
            match command {
                "uci" => self.identify(),
                "isready" => println!("readyok"),
                "stop" => self.halt(),
                "quit" => return self.halt(),
                "ucinewgame" => {
                    self.wait_or_halt();
                    self.new_game();
                }
                "setoption" => {
                    self.wait_or_halt();
                    self.set_option(args);
                }
                "position" => {
                    self.wait_or_halt();
                    if let Err(e) = self.set_position(args) {
                        println!("info string error: {e}");
                    }
                }
                "go" => {
                    self.wait_or_halt();
                    self.go(args);
                }
                "eval" => {
                    self.wait();
                    let mut ev = Evaluator::new();
                    ev.set_net(if self.use_net { self.net.clone() } else { None });
                    ev.reset(&self.board);
                    println!("info string eval {} cp for the side to move", ev.evaluate(&self.board));
                }
                "d" => println!("{}", self.board.fen()),
                _ => {}
            }
        }
        // Input closed: let a bounded search finish, so piped commands work.
        self.wait_or_halt();
    }

    /// A bounded search ends by itself. Do not hang on an endless one.
    fn wait_or_halt(&mut self) {
        if self.endless {
            self.halt();
        } else {
            self.wait();
        }
    }
}
