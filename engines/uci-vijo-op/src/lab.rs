//! Workshop, only built with `--features lab`. Four commands:
//!   gen   <out> <seconds> <nodes> <threads> <seed>     own games: fen|score|result|game
//!   fit   <weights.rs out> <epochs> <result share> <data files...>
//!   match <engine A> <engine B> <limit A> <limit B> <pairs> <threads> <seed> <games out>
//!   tune  <state file> <nodes> <pairs> <threads>        search settings, decided by games
//! Scores and results are from White's side. Results are 0, 1 (draw), 2.

use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::board::{Board, START_FEN};
use crate::judge::*;
use crate::movegen::{legal_moves, parse_move};
use crate::rng::Rng;
use crate::search::{Limits, Shared, Worker};
use crate::tt::Table;
use crate::types::*;
use crate::weights;

fn num<T: std::str::FromStr>(args: &[String], i: usize) -> T {
    args.get(i).and_then(|a| a.parse().ok()).unwrap_or_else(|| panic!("argument {} is missing or wrong", i + 1))
}

pub fn run(args: &[String]) -> bool {
    match args.first().map(String::as_str) {
        Some("gen") => gen(&args[1..]),
        Some("fit") => fit(&args[1..]),
        Some("match") => play_match(&args[1..]),
        Some("endings") => endings(&args[1..]),
        Some("tune") => tune(&args[1..]),
        _ => return false,
    }
    true
}

struct Game {
    boards: Vec<Board>,
    moves: Vec<Move>,
}

impl Game {
    fn random(rng: &mut Rng, plies: usize) -> Option<Game> {
        let mut g = Game { boards: vec![Board::from_fen(START_FEN).unwrap()], moves: vec![] };
        for _ in 0..plies {
            let list = legal_moves(g.now());
            if list.as_slice().is_empty() {
                return None;
            }
            g.push(list.as_slice()[rng.below(list.as_slice().len())]);
        }
        (!legal_moves(g.now()).as_slice().is_empty()).then_some(g)
    }
    fn now(&self) -> &Board {
        self.boards.last().unwrap()
    }
    fn push(&mut self, m: Move) {
        let next = self.now().make(m);
        self.boards.push(next);
        self.moves.push(m);
    }
    /// Result by the rules of chess: 0, 1, 2 from White's side.
    fn over(&self) -> Option<u8> {
        let b = self.now();
        if legal_moves(b).as_slice().is_empty() {
            return Some(if !b.in_check() { 1 } else if b.us() == WHITE { 0 } else { 2 });
        }
        let same = self.boards.iter().filter(|x| x.key == b.key).count();
        (b.halfmove >= 100 || b.insufficient_material() || same >= 3 || self.moves.len() >= 400).then_some(1)
    }
    fn keys(&self) -> Vec<u64> {
        self.boards[..self.boards.len() - 1].iter().map(|b| b.key).collect()
    }
}

// ---------------------------------------------------------------- own games

fn gen(a: &[String]) {
    let (secs, nodes, threads, seed): (u64, u64, u64, u64) = (num(a, 1), num(a, 2), num(a, 3), num(a, 4));
    let out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&a[0]).expect("open output"));
    let (games, rows) = (AtomicU64::new(0), AtomicU64::new(0));
    let start = Instant::now();
    std::thread::scope(|s| {
        for t in 0..threads {
            let (out, games, rows) = (&out, &games, &rows);
            std::thread::Builder::new()
                .stack_size(32 << 20)
                .spawn_scoped(s, move || {
                    let mut rng = Rng(seed * 1000 + t);
                    let shared = Arc::new(Shared {
                        table: Table::new(16),
                        stop: AtomicBool::new(false),
                        nodes: AtomicU64::new(0),
                    });
                    let mut w = Worker::new(shared.clone(), true);
                    while start.elapsed() < Duration::from_secs(secs) {
                        let plies = 6 + rng.below(5);
                        let Some(mut g) = Game::random(&mut rng, plies) else { continue };
                        shared.table.clear();
                        w.clear();
                        let mut text = String::new();
                        let (mut streak, mut lines, mut first) = (0, 0, true);
                        let id = seed << 32 | t << 24 | games.fetch_add(1, Relaxed);
                        let result = loop {
                            if let Some(r) = g.over() {
                                break Some(r);
                            }
                            let limits = Limits { nodes: Some(nodes), ..Limits::default() };
                            shared.stop.store(false, Relaxed);
                            shared.table.next_search();
                            let b = *g.now();
                            let o = w.think(&b, &g.keys(), limits, Instant::now(), false);
                            let score = if b.us() == WHITE { o.score } else { -o.score };
                            if std::mem::take(&mut first) && score.abs() > 150 {
                                break None;
                            }
                            if !b.in_check() && !o.best.is_noisy() && score.abs() < 2000 {
                                writeln!(text, "{}|{score}|RES|{id}", b.fen()).unwrap();
                                lines += 1;
                            }
                            streak = if score.abs() > 1200 { streak + 1 } else { 0 };
                            if streak >= 4 {
                                break Some(if score > 0 { 2 } else { 0 });
                            }
                            g.push(o.best);
                        };
                        if let Some(r) = result {
                            let text = text.replace("|RES|", &format!("|{r}|"));
                            out.lock().unwrap().write_all(text.as_bytes()).expect("write games");
                            rows.fetch_add(lines, Relaxed);
                        }
                    }
                })
                .expect("start thread");
        }
    });
    println!("{} games, {} positions, {:.0} s", games.load(Relaxed), rows.load(Relaxed), start.elapsed().as_secs_f64());
}

// ---------------------------------------------------------------- fitting

#[derive(Default)]
struct Notes {
    lin: Vec<(u16, i8)>,
    danger: [Vec<(u16, i8)>; 2],
}

impl Sink for Notes {
    fn lin(&mut self, side: usize, i: usize, n: i32) {
        if n != 0 {
            self.lin.push((i as u16, if side == WHITE { n } else { -n } as i8));
        }
    }
    fn danger(&mut self, side: usize, i: usize, n: i32) {
        if n != 0 {
            self.danger[side].push((i as u16, n as i8));
        }
    }
}

struct Row {
    from: u32,
    counts: [u8; 3],
    phase: f32,
    scale: [f32; 2],
    score: f32,
    result: f32,
}

#[derive(Default)]
struct Data {
    rows: Vec<Row>,
    notes: Vec<(u16, i8)>,
}

fn load(files: &[String]) -> (Data, Data) {
    let (mut train, mut check) = (Data::default(), Data::default());
    for f in files {
        for line in BufReader::new(std::fs::File::open(f).expect("open data")).lines() {
            let line = line.unwrap();
            let p: Vec<&str> = line.split('|').collect();
            if p.len() != 4 {
                continue;
            }
            let Ok(b) = Board::from_fen(p[0]) else { continue };
            let (score, result, game): (f32, f32, u64) =
                (p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap());
            let mut n = Notes::default();
            let phase = features(&b, &mut n);
            // Merge features both sides share, so equal ones cancel out.
            n.lin.sort_unstable_by_key(|x| x.0);
            let mut merged: Vec<(u16, i8)> = Vec::with_capacity(n.lin.len());
            for (i, c) in n.lin {
                match merged.last_mut() {
                    Some(l) if l.0 == i => l.1 += c,
                    _ => merged.push((i, c)),
                }
            }
            merged.retain(|x| x.1 != 0);
            let d = if Rng::step(game).1 % 10 == 0 { &mut check } else { &mut train };
            d.rows.push(Row {
                from: d.notes.len() as u32,
                counts: [merged.len() as u8, n.danger[0].len() as u8, n.danger[1].len() as u8],
                phase: phase as f32 / MAX_PHASE as f32,
                scale: [scale(&b, WHITE) as f32 / 64.0, scale(&b, BLACK) as f32 / 64.0],
                score,
                result: result / 2.0,
            });
            d.notes.extend(merged);
            d.notes.extend(&n.danger[0]);
            d.notes.extend(&n.danger[1]);
        }
    }
    (train, check)
}

const P: usize = 2 * LINEAR + DANGERS;

struct Seen {
    cp: f32,
    danger: [f32; 2],
    eg_part: f32,
}

fn forward(w: &[f32], d: &Data, r: &Row) -> Seen {
    let n = &d.notes[r.from as usize..];
    let (mut mg, mut eg) = (0.0, 0.0);
    let (a, z) = (r.counts[0] as usize, r.counts[0] as usize + r.counts[1] as usize);
    for &(i, c) in &n[..a] {
        mg += w[i as usize] * c as f32;
        eg += w[LINEAR + i as usize] * c as f32;
    }
    let sum = |n: &[(u16, i8)]| n.iter().map(|&(i, c)| w[2 * LINEAR + i as usize] * c as f32).sum::<f32>();
    let danger = [sum(&n[a..z]), sum(&n[z..z + r.counts[2] as usize])];
    let [dw, dk] = danger.map(|x| x.clamp(0.0, MAX_DANGER as f32));
    mg += (dw * dw - dk * dk) / 64.0;
    eg += dw - dk;
    let eg_part = (1.0 - r.phase) * r.scale[if eg >= 0.0 { 0 } else { 1 }];
    Seen { cp: (mg * r.phase + eg * eg_part) / UNIT as f32, danger, eg_part }
}

fn sigmoid(cp: f32, k: f32) -> f32 {
    1.0 / (1.0 + (-cp / k).exp())
}

fn error(w: &[f32], d: &Data, k: f32, share: f32) -> f64 {
    let sum: f64 = d
        .rows
        .iter()
        .map(|r| {
            let goal = share * r.result + (1.0 - share) * sigmoid(r.score, k);
            ((sigmoid(forward(w, d, r).cp, k) - goal) as f64).powi(2)
        })
        .sum();
    sum / d.rows.len() as f64
}

fn fit(a: &[String]) {
    let (epochs, share): (usize, f32) = (num(a, 1), num(a, 2));
    let start = Instant::now();
    let (train, check) = load(&a[3..]);
    println!("{} positions to learn from, {} to check, {:.0} s", train.rows.len(), check.rows.len(), start.elapsed().as_secs_f64());
    // How a search score turns into a result, from the games themselves.
    let k = (100..500)
        .step_by(10)
        .map(|k| k as f32)
        .min_by_key(|&k| {
            let e: f64 = train.rows.iter().map(|r| ((sigmoid(r.score, k) - r.result) as f64).powi(2)).sum();
            (e * 1e6) as u64
        })
        .unwrap();
    let mut w: Vec<f32> =
        weights::MG.iter().chain(&weights::EG).chain(&weights::DANGER).map(|&x| x as f32).collect();
    assert_eq!(w.len(), P);
    let home = w.clone();
    println!("score scale {k}; before: learn {:.6} check {:.6}", error(&w, &train, k, share), error(&w, &check, k, share));
    let (mut m, mut v) = (vec![0f32; P], vec![0f32; P]);
    let mut best = (error(&w, &check, k, share), w.clone());
    let mut rng = Rng(7);
    let mut order: Vec<u32> = (0..train.rows.len() as u32).collect();
    let mut step = 0;
    for epoch in 0..epochs {
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let rate = 3.0 * (1.0 - epoch as f32 / epochs as f32).powi(2) + 0.05;
        for batch in order.chunks(8192) {
            let mut g = vec![0f32; P];
            for &i in batch {
                let r = &train.rows[i as usize];
                let s = forward(&w, &train, r);
                let p = sigmoid(s.cp, k);
                let goal = share * r.result + (1.0 - share) * sigmoid(r.score, k);
                let d = (p - goal) * p * (1.0 - p) * 4.0 / UNIT as f32;
                let n = &train.notes[r.from as usize..];
                let (a, z) = (r.counts[0] as usize, r.counts[0] as usize + r.counts[1] as usize);
                for &(i, c) in &n[..a] {
                    g[i as usize] += d * r.phase * c as f32;
                    g[LINEAR + i as usize] += d * s.eg_part * c as f32;
                }
                for (side, part) in [&n[a..z], &n[z..z + r.counts[2] as usize]].into_iter().enumerate() {
                    let x = s.danger[side];
                    if x > 0.0 && x < MAX_DANGER as f32 {
                        let sign = if side == 0 { d } else { -d };
                        let slope = sign * (r.phase * x / 32.0 + s.eg_part);
                        for &(i, c) in part {
                            g[2 * LINEAR + i as usize] += slope * c as f32;
                        }
                    }
                }
            }
            step += 1;
            let (c1, c2) = (1.0 - 0.9f32.powi(step), 1.0 - 0.999f32.powi(step));
            for j in 0..P {
                // A light pull back to the start keeps rare features sane.
                let gj = g[j] / batch.len() as f32 + 1e-8 * (w[j] - home[j]);
                m[j] = 0.9 * m[j] + 0.1 * gj;
                v[j] = 0.999 * v[j] + 0.001 * gj * gj;
                w[j] -= rate * (m[j] / c1) / ((v[j] / c2).sqrt() + 1e-7);
            }
        }
        let e = error(&w, &check, k, share);
        if e < best.0 {
            best = (e, w.clone());
        }
        if epoch % 5 == 4 || epoch + 1 == epochs {
            println!("round {} check {e:.6} best {:.6} ({:.0} s)", epoch + 1, best.0, start.elapsed().as_secs_f64());
        }
    }
    save(&a[0], &best.1);
}

fn save(path: &str, w: &[f32]) {
    let mut s = String::from("//! Fitted by `lab fit` on the engine's own games. Eighths of a centipawn. Do not edit by hand.\n\n");
    let parts = [
        ("MG: [i16; crate::judge::LINEAR]", &w[..LINEAR]),
        ("EG: [i16; crate::judge::LINEAR]", &w[LINEAR..2 * LINEAR]),
        ("DANGER: [i16; crate::judge::DANGERS]", &w[2 * LINEAR..]),
    ];
    for (head, part) in parts {
        writeln!(s, "pub const {head} = [").unwrap();
        for row in part.chunks(16) {
            let row: Vec<String> = row.iter().map(|x| format!("{}", x.round().clamp(-30000.0, 30000.0) as i16)).collect();
            writeln!(s, "    {},", row.join(", ")).unwrap();
        }
        s.push_str("];\n");
    }
    s.push_str(&ending_text(&weights::ENDING));
    std::fs::write(path, s).expect("write weights");
}

fn ending_text(t: &[u8]) -> String {
    let mut s = String::from("pub const ENDING: [u8; crate::judge::ENDINGS] = [\n");
    for row in t.chunks(24) {
        let row: Vec<String> = row.iter().map(|x| x.to_string()).collect();
        writeln!(s, "    {},", row.join(", ")).unwrap();
    }
    s + "];\n"
}

/// How much of an endgame plus is really worth, per kind of ending, from the results of our own games.
/// Whole games are kept apart for the check. Kinds with few games stay close to the value in the source.
fn endings(a: &[String]) {
    const TOP: usize = 48; // factors 0, 2, .. 94 out of 64
    let mut sums = vec![[[0f64; TOP]; 2]; ENDINGS];
    let mut seen: Vec<std::collections::HashSet<u64>> = vec![Default::default(); ENDINGS];
    let mut rows = vec![[0u32; 2]; ENDINGS];
    let value = |mg: i32, eg: i32, phase: i32, f: i32| {
        (mg as f32 * phase as f32 + (eg * f) as f32 / 64.0 * (MAX_PHASE - phase) as f32) / (MAX_PHASE * UNIT) as f32
    };
    for f in &a[1..] {
        for line in BufReader::new(std::fs::File::open(f).expect("open data")).lines() {
            let line = line.unwrap();
            let p: Vec<&str> = line.split('|').collect();
            if p.len() != 4 {
                continue;
            }
            let Ok(b) = Board::from_fen(p[0]) else { continue };
            let (mg, eg, phase) = crate::judge::halves(&b);
            if phase > 12 || eg == 0 {
                continue;
            }
            let strong = if eg > 0 { WHITE } else { BLACK };
            if b.of(strong, PAWN) == 0 {
                continue;
            }
            let (result, game): (f32, u64) = (p[2].parse().unwrap(), p[3].parse().unwrap());
            let part = (Rng::step(game).1 % 5 == 0) as usize;
            let e = ending(&b, strong);
            rows[e][part] += 1;
            if part == 0 {
                seen[e].insert(game);
            }
            for (i, sum) in sums[e][part].iter_mut().enumerate() {
                let miss = sigmoid(value(mg, eg, phase, 2 * i as i32), 150.0) - result / 2.0;
                *sum += (miss * miss) as f64;
            }
        }
    }
    let mut table = weights::ENDING;
    let (mut before, mut after, mut total) = (0.0, 0.0, 0);
    for e in 0..ENDINGS {
        let old = table[e] as f64;
        let n = rows[e][0].max(1) as f64;
        // Positions of one game are alike, so trust grows with the number of games.
        let trust = n / (seen[e].len().max(1) as f64);
        let cost = |i: usize| sums[e][0][i] / trust + 15.0 * ((2 * i) as f64 / 64.0 - old / 64.0).powi(2);
        let pick = (0..TOP).min_by(|&x, &y| cost(x).total_cmp(&cost(y))).unwrap();
        if !seen[e].is_empty() {
            table[e] = 2 * pick as u8;
        }
        before += sums[e][1][(old / 2.0).round() as usize];
        after += sums[e][1][table[e] as usize / 2];
        total += rows[e][1];
        if seen[e].len() >= 30 {
            println!("kind {} pawns {} lead {}: {} games, {old} -> {}", e / 24, e / 4 % 6, e % 4, seen[e].len(), table[e]);
        }
    }
    println!("check on {total} positions of other games: {:.6} -> {:.6}", before / total as f64, after / total as f64);
    std::fs::write(&a[0], ending_text(&table)).expect("write table");
}

// ---------------------------------------------------------------- matches

struct Engine {
    child: Child,
    to: ChildStdin,
    from: BufReader<ChildStdout>,
    limit: String,
}

impl Engine {
    /// `limit` is a node count, or `d8` for depth 8.
    fn start(path: &str, limit: &str) -> Engine {
        let limit = match limit.strip_prefix('d') {
            Some(depth) => format!("go depth {depth}"),
            None => format!("go nodes {limit}"),
        };
        let mut child =
            Command::new(path).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("start engine");
        let (to, from) = (child.stdin.take().unwrap(), BufReader::new(child.stdout.take().unwrap()));
        let mut e = Engine { child, to, from, limit };
        e.say("setoption name Hash value 16");
        e.sync();
        e
    }
    fn say(&mut self, s: &str) {
        writeln!(self.to, "{s}").expect("engine is alive");
    }
    fn sync(&mut self) {
        self.say("isready");
        self.until("readyok");
    }
    fn until(&mut self, word: &str) -> (String, i32) {
        let (mut line, mut score) = (String::new(), 0);
        loop {
            line.clear();
            assert!(self.from.read_line(&mut line).unwrap_or(0) > 0, "engine died");
            let w: Vec<&str> = line.split_whitespace().collect();
            if w.first() == Some(&word) {
                return (w.get(1).unwrap_or(&"").to_string(), score);
            }
            if let Some(i) = w.iter().position(|x| *x == "score") {
                let v: i32 = w[i + 2].parse().unwrap_or(0);
                score = if w[i + 1] == "cp" { v } else if v > 0 { MATE } else { -MATE };
            }
        }
    }
    fn go(&mut self, moves: &str) -> (String, i32) {
        self.say(&format!("position startpos moves{moves}"));
        let limit = self.limit.clone();
        self.say(&limit);
        self.until("bestmove")
    }
}

/// Result for White, moves played.
fn one_game(white: &mut Engine, black: &mut Engine, mut g: Game) -> (u8, String, &'static str) {
    for e in [&mut *white, &mut *black] {
        e.say("ucinewgame");
        e.sync();
    }
    let mut text: String = g.moves.iter().map(|m| format!(" {}", m.uci())).collect();
    let (mut streak, mut sign) = (0, 0);
    loop {
        if let Some(r) = g.over() {
            return (r, text, "rules");
        }
        let side = g.now().us();
        let (m, score) = if side == WHITE { &mut *white } else { &mut *black }.go(&text);
        let Some(mv) = parse_move(g.now(), &m) else { return (if side == WHITE { 0 } else { 2 }, text, "illegal") };
        // Both engines must agree for six plies in a row that it is decided.
        let s = if side == WHITE { score } else { -score };
        streak = if s.abs() >= 800 && s.signum() == sign { streak + 1 } else { (s.abs() >= 800) as i32 };
        sign = s.signum();
        if streak >= 6 {
            return (if s > 0 { 2 } else { 0 }, text, "agreed");
        }
        text += &format!(" {m}");
        g.push(mv);
    }
}

/// Chance that the side with `w` wins and `l` losses is the better one.
fn likelihood(w: f64, l: f64) -> f64 {
    if w + l == 0.0 {
        return 0.5;
    }
    let x = (w - l) / (2.0 * (w + l)).sqrt();
    // Complementary error function, Numerical approximation good to 1e-7.
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    let c = [
        -1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806, 0.27886807, -1.13520398, 1.48851587,
        -0.82215223, 0.17087277,
    ];
    let e = t * (-x * x + c.iter().rev().fold(0.0, |s, k| s * t + k)).exp();
    if x >= 0.0 { 1.0 - e / 2.0 } else { e / 2.0 }
}

fn play_match(a: &[String]) {
    let (pairs, threads, seed): (usize, usize, u64) = (num(a, 4), num(a, 5), num(a, 6));
    let log = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&a[7]).expect("open games file"));
    let next = AtomicUsize::new(0);
    let score = Mutex::new([0u32; 3]); // A lost, draw, A won
    let start = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let (mut ea, mut eb) = (Engine::start(&a[0], &a[2]), Engine::start(&a[1], &a[3]));
                loop {
                    let pair = next.fetch_add(1, Relaxed);
                    if pair >= pairs {
                        break;
                    }
                    let mut rng = Rng(seed.wrapping_mul(1_000_003) + pair as u64);
                    // Random start, kept only when a shallow look by A and by B calls it level.
                    let opening = loop {
                        let plies = 8 + rng.below(2);
                        let Some(g) = Game::random(&mut rng, plies) else { continue };
                        let text: String = g.moves.iter().map(|m| format!(" {}", m.uci())).collect();
                        if [&mut ea, &mut eb].into_iter().all(|e| {
                            e.say("ucinewgame");
                            e.sync();
                            e.go(&text).1.abs() <= 80
                        }) {
                            break g;
                        }
                    };
                    for a_white in [true, false] {
                        let g = Game { boards: opening.boards.clone(), moves: opening.moves.clone() };
                        let (r, moves, how) =
                            if a_white { one_game(&mut ea, &mut eb, g) } else { one_game(&mut eb, &mut ea, g) };
                        let for_a = if a_white { r } else { 2 - r };
                        let mut n = score.lock().unwrap();
                        n[for_a as usize] += 1;
                        writeln!(log.lock().unwrap(), "{pair} {} {r} {how}{moves}", if a_white { 'w' } else { 'b' }).unwrap();
                        let (l, d, w) = (n[0] as f64, n[1] as f64, n[2] as f64);
                        let total = l + d + w;
                        if total as u32 % 20 == 0 {
                            let p = ((w + d / 2.0) / total).clamp(0.001, 0.999);
                            println!(
                                "{total:.0} games: +{w} ={d} -{l}  {:.1}%  Elo {:+.0}  better with {:.1}%  ({:.0} s)",
                                100.0 * p,
                                -400.0 * (1.0 / p - 1.0).log10(),
                                100.0 * likelihood(w, l),
                                start.elapsed().as_secs_f64()
                            );
                        }
                    }
                }
                for mut e in [ea, eb] {
                    e.say("quit");
                    let _ = e.child.wait();
                }
            });
        }
    });
}

// ---------------------------------------------------------------- tuning

/// All settings at once: each pair of games compares a small random nudge with
/// its opposite and moves the settings a little towards the winner (SPSA).
/// The state file keeps the pair count and the values, so a restart goes on.
fn tune(a: &[String]) {
    use crate::knobs::LIST;
    let (pairs, threads): (usize, usize) = (num(a, 2), num(a, 3));
    let me = std::env::current_exe().unwrap().to_string_lossy().to_string();
    let mut value: Vec<f64> = LIST.iter().map(|k| k.1 as f64).collect();
    let mut played = 0usize;
    if let Ok(text) = std::fs::read_to_string(&a[0]) {
        for line in text.lines() {
            let w: Vec<&str> = line.split_whitespace().collect();
            if w[0] == "pairs" {
                played = w[1].parse().unwrap();
            } else if let Some(i) = LIST.iter().position(|k| k.0 == w[0]) {
                value[i] = w[1].parse().unwrap();
            }
        }
    }
    let state = Mutex::new((played, value));
    let next = AtomicUsize::new(played);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let (mut up, mut down) = (Engine::start(&me, &a[1]), Engine::start(&me, &a[1]));
                loop {
                    let n = next.fetch_add(1, Relaxed);
                    if n >= pairs {
                        break;
                    }
                    let mut rng = Rng(0x5EED_0000_0000 + n as u64);
                    let now = state.lock().unwrap().1.clone();
                    let share = 1.0 + n as f64;
                    let reach = share.powf(-0.101);
                    let signs: Vec<f64> = LIST.iter().map(|_| if rng.below(2) == 0 { 1.0 } else { -1.0 }).collect();
                    let least = |i: usize| if LIST[i].1 > 0 { 1.0 } else { f64::MIN };
                    for (e, dir) in [(&mut up, 1.0), (&mut down, -1.0)] {
                        for (i, k) in LIST.iter().enumerate() {
                            let x = now[i] + dir * signs[i] * k.2 as f64 * reach * 2.0;
                            e.say(&format!("setoption name {} value {}", k.0, x.max(least(i)).round() as i64));
                        }
                        e.sync();
                    }
                    let opening = loop {
                        let plies = 8 + rng.below(2);
                        let Some(g) = Game::random(&mut rng, plies) else { continue };
                        let text: String = g.moves.iter().map(|m| format!(" {}", m.uci())).collect();
                        up.say("ucinewgame");
                        up.sync();
                        if up.go(&text).1.abs() <= 80 {
                            break g;
                        }
                    };
                    let copy = || Game { boards: opening.boards.clone(), moves: opening.moves.clone() };
                    let first = one_game(&mut up, &mut down, copy()).0 as f64;
                    let second = 2.0 - one_game(&mut down, &mut up, copy()).0 as f64;
                    let gain = (first + second) / 2.0 - 1.0; // -1 to 1 for the upward nudge
                    let mut st = state.lock().unwrap();
                    st.0 += 1;
                    let rate = 0.035 * (1.0 + pairs as f64 * 0.1).powf(0.602) / (share + pairs as f64 * 0.1).powf(0.602);
                    for (i, k) in LIST.iter().enumerate() {
                        st.1[i] = (st.1[i] + rate * gain * signs[i] * k.2 as f64 / reach).max(least(i));
                    }
                    if st.0 % 50 == 0 {
                        let mut text = format!("pairs {}\n", st.0);
                        for (k, v) in LIST.iter().zip(&st.1) {
                            writeln!(text, "{} {v:.2} (from {})", k.0, k.1).unwrap();
                        }
                        let temp = format!("{}.new", a[0]);
                        std::fs::write(&temp, text).expect("write state");
                        std::fs::rename(&temp, &a[0]).expect("write state");
                    }
                }
                for mut e in [up, down] {
                    e.say("quit");
                    let _ = e.child.wait();
                }
            });
        }
    });
}
