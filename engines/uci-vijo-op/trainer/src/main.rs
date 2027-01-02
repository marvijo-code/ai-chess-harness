//! CPU trainer for the uci-vijo-op network. See README.md.

mod data;
mod net;
mod train;

use data::{validation, Rec, Rng};
use net::*;
use sfbinpack::chess::position::Position;
use std::collections::HashMap;
use std::error::Error;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::str::FromStr;

const USAGE: &str = "commands:
  gradcheck --data FILE
  train     --data FILE --out DIR --positions N --seconds N [--threads 2] [--max-threads 2] [--yield-to TEXT]
  export    --data FILE --checkpoint FILE --net FILE --reference FILE
  eval      --net FILE --fen FEN";

/// Start, castled middlegame with Black to move, mixed castling sides, queen down, pawn ending.
const REFERENCE_FENS: [&str; 5] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/2NB1N2/PP3PPP/R1BQ1RK1 b - - 3 10",
    "2kr1b1r/ppp1pppp/2n2n2/3q4/3P2b1/2P2N2/PP2BPPP/RNBQ1RK1 w - - 5 9",
    "rnb1kbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 0 3",
    "8/5pk1/6p1/8/3P4/4K3/5PP1/8 b - - 0 40",
];

struct Args(HashMap<String, String>);

impl Args {
    fn parse(items: impl Iterator<Item = String>) -> Result<Args, Box<dyn Error>> {
        let (mut map, mut items) = (HashMap::new(), items);
        while let Some(k) = items.next() {
            let name = k.strip_prefix("--").ok_or_else(|| format!("unexpected {k}\n{USAGE}"))?;
            let value = items.next().ok_or_else(|| format!("{k} needs a value"))?;
            map.insert(name.to_owned(), value);
        }
        Ok(Args(map))
    }
    fn text(&self, name: &str) -> Result<&str, Box<dyn Error>> {
        Ok(self.0.get(name).ok_or_else(|| format!("missing --{name}\n{USAGE}"))?)
    }
    fn get<T: FromStr>(&self, name: &str, default: T) -> Result<T, Box<dyn Error>> {
        match self.0.get(name) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| format!("bad value for --{name}: {v}").into()),
        }
    }
}

/// Compares the AVX2 gradient with central differences of the plain f64 loss.
fn gradcheck(data: &Path) -> Result<(), Box<dyn Error>> {
    let recs: Vec<Rec> = validation(data, 256)?.into_iter().map(|(_, r)| r).collect();
    let (mut rng, mut w) = (Rng(7), Floats::zeros(PARAMS));
    for x in w.iter_mut() {
        *x = rng.signed() * 0.3;
    }
    let mut g = Floats::zeros(PARAMS);
    // SAFETY: AVX2 and FMA are checked in main().
    let fast = unsafe { backward(&w, &mut g, &recs) };
    let mut p: Vec<f64> = w.iter().map(|&x| x as f64).collect();
    println!("loss: avx2 {fast:.9} f64 {:.9}", reference_loss(&p, &recs));
    let mut picks: Vec<usize> = Vec::new();
    for (lo, hi) in [(0, FT_BIAS), (FT_BIAS, OUT), (OUT, OUT_BIAS), (OUT_BIAS, PARAMS)] {
        let live: Vec<usize> = (lo..hi).filter(|&i| g[i] != 0.0).collect();
        picks.extend((0..if lo == 0 { 60 } else { 15 }).map(|_| live[rng.below(live.len())]));
    }
    let (mut diff, mut size, mut worst) = (0f64, 0f64, 0f64);
    for &i in &picks {
        let (eps, old) = (1e-6, p[i]);
        p[i] = old + eps;
        let up = reference_loss(&p, &recs);
        p[i] = old - eps;
        let down = reference_loss(&p, &recs);
        p[i] = old;
        let (num, ana) = ((up - down) / (2.0 * eps), g[i] as f64);
        diff += (num - ana).powi(2);
        size += num * num;
        worst = worst.max((num - ana).abs() / (num.abs() + ana.abs()).max(1e-3));
    }
    let rel = (diff / size).sqrt();
    println!("{} weights: relative error {rel:.2e}, worst single {worst:.2e}", picks.len());
    if rel > 1e-3 || (fast - reference_loss(&p, &recs)).abs() > 1e-2 {
        return Err("gradient check failed".into());
    }
    println!("gradient check passed");
    Ok(())
}

/// Writes the net, then proves the file matches the float model on held-out positions.
fn export(data: &Path, checkpoint: &Path, path: &Path, reference: &Path) -> Result<(), Box<dyn Error>> {
    let st = train::State::load(checkpoint)?;
    let fitted = quantise_fitted(&st.avg, &data::calibration(data, 60_000)?);
    train::write_atomic(path, &to_bytes(&fitted))?;
    let net = from_bytes(&std::fs::read(path)?)?;

    let held_out = validation(data, train::VAL_POSITIONS)?;
    println!("bytes {} step {} positions {}", NET_BYTES, st.step, st.positions);
    let mut mean = 0.0;
    for (name, q) in [("plain rounding", &quantise(&st.avg)), ("fitted rounding", &net)] {
        let mut errors: Vec<f64> = held_out[..1000]
            .iter()
            .map(|(pos, r)| (evaluate(q, pos) as f64 - (forward(&st.avg, r) * SCALE) as f64).abs())
            .collect();
        errors.sort_by(f64::total_cmp);
        mean = errors.iter().sum::<f64>() / 1000.0;
        let loss: f64 = held_out[..20_000]
            .iter()
            .map(|(pos, r)| (sigmoid(evaluate(q, pos) as f32 / SCALE) - target(r)).powi(2) as f64)
            .sum();
        println!(
            "{name} vs float, 1000 held-out positions: mean {mean:.2} p99 {:.2} max {:.2}; loss on 20000 {:.6}",
            errors[989], errors[999], loss / 20_000.0
        );
    }
    let recs: Vec<Rec> = held_out.iter().map(|(_, r)| *r).collect();
    println!("float loss on the same 20000 {:.6}", train::mean_loss(&st.avg, &recs[..20_000], 2));
    let widest = (0..BUCKETS)
        .map(|b| net[OUT + b * 2 * HIDDEN..][..2 * HIDDEN].iter().map(|&w| w.unsigned_abs() as i64).sum::<i64>() * 65025)
        .max()
        .unwrap();
    println!("largest possible output sum {widest}, i32 limit {}", i32::MAX);
    println!("validation loss start {:.6} now {:.6}", st.val_start, train::mean_loss(&st.avg, &recs, 2));
    let (mut agree, mut decided) = (0, 0);
    for (pos, r) in held_out[..10_000].iter().filter(|(_, r)| r.score.abs() >= 50) {
        decided += 1;
        agree += ((evaluate(&net, pos) > 0) == (r.score > 0)) as u32;
    }
    println!("same side preferred as the search score: {agree} of {decided} positions with |score| >= 50");

    let mut text = String::from("# FEN <tab> quantised evaluation for the side to move\n");
    for fen in REFERENCE_FENS {
        writeln!(text, "{fen}\t{}", evaluate(&net, &position(fen)?))?;
    }
    train::write_atomic(reference, text.as_bytes())?;
    print!("{text}");
    if mean > 6.0 {
        return Err("quantised net is too far from the float model".into());
    }
    Ok(())
}

fn position(fen: &str) -> Result<Position, Box<dyn Error>> {
    Position::from_fen(fen).map_err(|e| format!("bad FEN: {e:?}").into())
}

fn main() -> Result<(), Box<dyn Error>> {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        return Err("this trainer needs a CPU with AVX2 and FMA".into());
    }
    let mut items = std::env::args().skip(1);
    let command = items.next().ok_or(USAGE)?;
    let a = Args::parse(items)?;
    match command.as_str() {
        "gradcheck" => gradcheck(Path::new(a.text("data")?)),
        "export" => export(
            Path::new(a.text("data")?),
            Path::new(a.text("checkpoint")?),
            Path::new(a.text("net")?),
            Path::new(a.text("reference")?),
        ),
        "eval" => {
            let net = from_bytes(&std::fs::read(a.text("net")?)?)?;
            println!("{}", evaluate(&net, &position(a.text("fen")?)?));
            Ok(())
        }
        "train" => {
            let threads = a.get("threads", 2usize)?.max(1);
            let config = train::Config {
                data: PathBuf::from(a.text("data")?),
                out: PathBuf::from(a.text("out")?),
                positions: a.text("positions")?.parse()?,
                seconds: a.text("seconds")?.parse::<u64>()?.max(1),
                batch: a.get("batch", 16_384usize)?.max(1),
                pool: a.get("pool", 12_000_000usize)?.max(1),
                lr: a.get("lr", 0.001)?,
                lr_end: a.get("lr-end", 0.00001)?,
                threads,
                max_threads: a.get("max-threads", threads)?.max(threads),
                yield_to: a.get("yield-to", String::new())?,
                checkpoint_secs: a.get("checkpoint-seconds", 240)?,
            };
            let last = train::train(&config)?;
            let at = |name: &str| config.out.join(name);
            // The trained weights are safe in latest.ckpt, so a failed export must not restart training.
            if let Err(e) = export(&config.data, &at("latest.ckpt"), &at("vijo-op.nnue"), &at("reference.txt")) {
                eprintln!("export failed, run it by hand: {e}");
            }
            Ok(train::write_atomic(&at("DONE"), last.as_bytes())?)
        }
        _ => Err(USAGE.into()),
    }
}
