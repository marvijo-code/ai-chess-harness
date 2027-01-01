//! The training loop: gradient shards, AdamW, checkpoints, progress file.

use crate::data::{validation, Loader, Rec, Rng};
use crate::net::*;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Barrier, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const VAL_POSITIONS: usize = 131_072;
const SHARD: usize = 1024;
const UPDATE_BLOCK: usize = 8192;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const DECAY: f32 = 0.01;
/// The exported net is a running average of the weights (about the last 1000 steps).
const AVERAGE: f32 = 0.999;
const MAGIC: &[u8; 8] = b"VIJOCK01";

pub struct Config {
    pub data: PathBuf,
    pub out: PathBuf,
    pub positions: u64,
    pub seconds: u64,
    pub batch: usize,
    pub pool: usize,
    pub lr: f32,
    pub lr_end: f32,
    /// Threads while the other project runs, and after it has ended.
    pub threads: usize,
    pub max_threads: usize,
    pub yield_to: String,
    pub checkpoint_secs: u64,
}

pub struct State {
    pub step: u64,
    pub positions: u64,
    pub start_unix: u64,
    pub epoch: u64,
    pub chunk: u64,
    pub val_start: f64,
    pub w: Floats,
    pub m: Floats,
    pub v: Floats,
    pub avg: Floats,
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Write to a temp file, then rename, so readers never see half a file.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    let mut f = fs::File::create(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    fs::rename(tmp, path)
}

impl State {
    pub fn fresh() -> State {
        let (mut rng, mut w) = (Rng(158), Floats::zeros(PARAMS));
        for x in &mut w[..FT_BIAS] {
            *x = rng.signed() * 0.06;
        }
        for x in &mut w[FT_BIAS..OUT] {
            *x = 0.1;
        }
        for x in &mut w[OUT..OUT_BIAS] {
            *x = rng.signed() * 0.06;
        }
        let mut avg = Floats::zeros(PARAMS);
        avg.copy_from_slice(&w);
        State {
            step: 0,
            positions: 0,
            start_unix: now(),
            epoch: 0,
            chunk: 0,
            val_start: 0.0,
            w,
            avg,
            m: Floats::zeros(PARAMS),
            v: Floats::zeros(PARAMS),
        }
    }

    fn save(&self, path: &Path) -> io::Result<()> {
        let mut b = Vec::with_capacity(64 + 16 * PARAMS);
        b.extend_from_slice(MAGIC);
        for x in [self.step, self.positions, self.start_unix, self.epoch, self.chunk, self.val_start.to_bits()] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for a in [&self.w, &self.m, &self.v, &self.avg] {
            b.extend(a.iter().flat_map(|x| x.to_le_bytes()));
        }
        write_atomic(path, &b)
    }

    pub fn load(path: &Path) -> io::Result<State> {
        let b = fs::read(path)?;
        if b.len() != 56 + 16 * PARAMS || &b[..8] != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a checkpoint of this trainer"));
        }
        let word = |i: usize| u64::from_le_bytes(b[8 + 8 * i..16 + 8 * i].try_into().unwrap());
        let array = |i: usize| {
            let mut a = Floats::zeros(PARAMS);
            for (x, c) in a.iter_mut().zip(b[56 + 4 * PARAMS * i..].chunks_exact(4)) {
                *x = f32::from_le_bytes(c.try_into().unwrap());
            }
            a
        };
        Ok(State {
            step: word(0),
            positions: word(1),
            start_unix: word(2),
            epoch: word(3),
            chunk: word(4),
            val_start: f64::from_bits(word(5)),
            w: array(0),
            m: array(1),
            v: array(2),
            avg: array(3),
        })
    }
}

/// Lets threads write to disjoint parts of one array.
#[derive(Clone, Copy)]
struct Shared(*mut f32);
// SAFETY: every user below works on a block index handed out once by an atomic counter.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}
impl Shared {
    unsafe fn part(&self, at: usize, n: usize) -> &mut [f32] {
        std::slice::from_raw_parts_mut(self.0.add(at), n)
    }
}

struct Step {
    lr: f32,
    fix1: f32,
    fix2: f32,
    scale: f32,
}

#[target_feature(enable = "avx2,fma")]
unsafe fn update(s: &Step, g: &mut [f32], w: &mut [f32], m: &mut [f32], v: &mut [f32], avg: &mut [f32]) {
    let n = g.len();
    assert!(w.len() == n && m.len() == n && v.len() == n && avg.len() == n);
    for i in 0..n {
        let x = g[i] * s.scale;
        g[i] = 0.0;
        m[i] = BETA1 * m[i] + (1.0 - BETA1) * x;
        v[i] = BETA2 * v[i] + (1.0 - BETA2) * x * x;
        let move_by = m[i] * s.fix1 / ((v[i] * s.fix2).sqrt() + 1e-8);
        let next = w[i] - s.lr * (move_by + DECAY * w[i]);
        w[i] = next.max(-CLIP).min(CLIP);
        avg[i] += (1.0 - AVERAGE) * (w[i] - avg[i]);
    }
}

/// One step on `threads` threads. The next batch is read at the same time.
/// Returns the summed loss.
fn step(st: &mut State, s: &Step, grads: &mut [Floats], batch: &[Rec], loader: &mut Loader, next: &mut Vec<Rec>) -> io::Result<f64> {
    let threads = grads.len();
    let shared: Vec<Shared> = grads.iter_mut().map(|g| Shared(g.as_mut_ptr())).collect();
    let (wp, mp) = (Shared(st.w.as_mut_ptr()), Shared(st.m.as_mut_ptr()));
    let (vp, ap) = (Shared(st.v.as_mut_ptr()), Shared(st.avg.as_mut_ptr()));
    let (weights, size) = (&st.w, batch.len());
    let (shards, blocks) = (size.div_ceil(SHARD), PARAMS.div_ceil(UPDATE_BLOCK));
    let (take_shard, take_block) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let load = Mutex::new(Some((loader, next)));
    let total = Mutex::new(Ok(0f64));
    let barrier = Barrier::new(threads);
    let work = |own: &mut Floats| {
        let job = load.lock().unwrap().take();
        if let Some((loader, next)) = job {
            if let Err(e) = loader.fill(next, size) {
                *total.lock().unwrap() = Err(e);
            }
        }
        let mut sum = 0.0;
        loop {
            let i = take_shard.fetch_add(1, Ordering::Relaxed);
            if i >= shards {
                break;
            }
            let part = &batch[i * SHARD..((i + 1) * SHARD).min(size)];
            // SAFETY: AVX2 and FMA are checked in main().
            sum += unsafe { backward(weights, own, part) };
        }
        if let Ok(t) = total.lock().unwrap().as_mut() {
            *t += sum;
        }
        // All gradients are done before any weight changes.
        barrier.wait();
        loop {
            let b = take_block.fetch_add(1, Ordering::Relaxed);
            if b >= blocks {
                break;
            }
            let at = b * UPDATE_BLOCK;
            let n = UPDATE_BLOCK.min(PARAMS - at);
            // SAFETY: block b belongs to this thread only, and after the barrier
            // nobody reads weights or writes gradients any more.
            unsafe {
                let sum = shared[0].part(at, n);
                for other in &shared[1..] {
                    for (a, x) in sum.iter_mut().zip(other.part(at, n)) {
                        *a += *x;
                        *x = 0.0;
                    }
                }
                update(s, sum, wp.part(at, n), mp.part(at, n), vp.part(at, n), ap.part(at, n));
            }
        }
    };
    std::thread::scope(|scope| {
        let (first, rest) = grads.split_first_mut().unwrap();
        for g in rest {
            scope.spawn(|| work(g));
        }
        work(first);
    });
    total.into_inner().unwrap()
}

pub fn mean_loss(p: &Floats, recs: &[Rec], threads: usize) -> f64 {
    let part = recs.len().div_ceil(threads);
    std::thread::scope(|s| {
        let jobs: Vec<_> = recs.chunks(part).map(|c| s.spawn(move || loss(p, c))).collect();
        jobs.into_iter().map(|j| j.join().unwrap()).sum::<f64>()
    }) / recs.len() as f64
}

/// Is a program whose path contains `pattern` running? Looks at the program name
/// only, so our own command line never matches.
fn running(pattern: &str) -> bool {
    !pattern.is_empty()
        && fs::read_dir("/proc").into_iter().flatten().flatten().any(|d| {
            fs::read(d.path().join("cmdline")).is_ok_and(|c| {
                let program = c.split(|&b| b == 0).next().unwrap_or_default();
                String::from_utf8_lossy(program).contains(pattern)
            })
        })
}

pub fn peak_ram_mb() -> u64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            let line = s.lines().find(|l| l.starts_with("VmHWM"))?;
            line.split_whitespace().nth(1)?.parse::<u64>().ok()
        })
        .map_or(0, |kb| kb / 1024)
}

/// Runs until the target or the deadline and returns the last progress record.
pub fn train(c: &Config) -> io::Result<String> {
    fs::create_dir_all(&c.out)?;
    let ckpt = c.out.join("latest.ckpt");
    let mut st = if ckpt.exists() { State::load(&ckpt)? } else { State::fresh() };
    let deadline = st.start_unix + c.seconds;
    println!("start: step {} positions {} deadline_unix {deadline}", st.step, st.positions);

    let val: Vec<Rec> = validation(&c.data, VAL_POSITIONS)?.into_iter().map(|(_, r)| r).collect();
    if st.step == 0 {
        st.val_start = mean_loss(&st.avg, &val, c.threads);
    }
    println!("validation loss at start {:.6}", st.val_start);
    let t = Instant::now();
    let mut loader = Loader::new(&c.data, c.pool, 160 ^ st.step, st.epoch, st.chunk)?;
    println!("shuffle pool filled in {:.1}s: read {} kept {}", t.elapsed().as_secs_f64(), loader.raw, loader.kept);

    let (mut batch, mut next) = (Vec::new(), Vec::new());
    loader.fill(&mut batch, c.batch)?;
    let mut grads: Vec<Floats> = (0..c.max_threads).map(|_| Floats::zeros(PARAMS)).collect();
    let mut threads = c.threads;
    let (mut alone_since, mut checked): (Option<Instant>, Option<Instant>) = (None, None);
    let (mut saved, mut shown) = (Instant::now(), Instant::now());
    let (mut shown_at, mut sum, mut count) = (st.positions, 0f64, 0u64);
    let mut val_now = mean_loss(&st.avg, &val, c.threads);
    loop {
        let finished = st.positions >= c.positions || now() >= deadline;
        if finished || shown.elapsed() >= Duration::from_secs(10) {
            let speed = (st.positions - shown_at) as f64 / shown.elapsed().as_secs_f64();
            let save = finished || saved.elapsed() >= Duration::from_secs(c.checkpoint_secs);
            if save {
                // The pool restarts from here after a crash, so a few positions repeat.
                (st.epoch, st.chunk) = (loader.epoch, loader.chunk_index());
                val_now = mean_loss(&st.avg, &val, threads);
                let written = st.save(&ckpt);
                if finished {
                    written?;
                } else if let Err(e) = written {
                    // A full disk must not end hours of training. The old file is intact.
                    eprintln!("checkpoint not written, will retry: {e}");
                }
                saved = Instant::now();
            }
            let json = format!(
                "{{\"state\":\"{}\",\"pid\":{},\"positions\":{},\"target_positions\":{},\"step\":{},\"positions_per_second\":{:.0},\"threads\":{},\"lr\":{:.6},\"train_loss\":{:.6},\"val_loss_start\":{:.6},\"val_loss\":{:.6},\"data_pass\":{},\"data_chunk\":{},\"bad_chunks\":{},\"peak_ram_mb\":{},\"started_unix\":{},\"deadline_unix\":{},\"updated_unix\":{}}}\n",
                if finished { "done" } else { "running" }, std::process::id(), st.positions, c.positions, st.step, speed, threads,
                rate(c, &st), sum / count.max(1) as f64, st.val_start, val_now, loader.epoch, loader.chunk_index(), loader.bad_chunks,
                peak_ram_mb(), st.start_unix, deadline, now()
            );
            if let Err(e) = write_atomic(&c.out.join("progress.json"), json.as_bytes()) {
                eprintln!("progress not written: {e}");
            }
            if save {
                print!("{json}");
            }
            if finished {
                return Ok(json);
            }
            (shown, shown_at, sum, count) = (Instant::now(), st.positions, 0.0, 0);
        }
        if checked.is_none_or(|t| t.elapsed() >= Duration::from_secs(10)) {
            checked = Some(Instant::now());
            // Give way at once. Take more threads only after five quiet minutes.
            if running(&c.yield_to) {
                (alone_since, threads) = (None, c.threads);
            } else if alone_since.get_or_insert_with(Instant::now).elapsed() >= Duration::from_secs(300) {
                threads = c.max_threads;
            }
        }
        let t = (st.step + 1).min(100_000) as i32;
        let s = Step {
            lr: rate(c, &st),
            fix1: 1.0 / (1.0 - BETA1.powi(t)),
            fix2: 1.0 / (1.0 - BETA2.powi(t)),
            scale: 1.0 / c.batch as f32,
        };
        let loss = step(&mut st, &s, &mut grads[..threads], &batch, &mut loader, &mut next)?;
        if !loss.is_finite() {
            return Err(io::Error::other("loss is not finite"));
        }
        std::mem::swap(&mut batch, &mut next);
        st.step += 1;
        st.positions += c.batch as u64;
        sum += loss;
        count += c.batch as u64;
    }
}

/// Cosine from lr to lr_end over positions or time, whichever is further along.
fn rate(c: &Config, st: &State) -> f32 {
    let time = now().saturating_sub(st.start_unix) as f32 / c.seconds as f32;
    let done = (st.positions as f32 / c.positions as f32).max(time).min(1.0);
    let warm = ((st.step + 1) as f32 / 200.0).min(1.0);
    warm * (c.lr_end + (c.lr - c.lr_end) * 0.5 * (1.0 + (std::f32::consts::PI * done).cos()))
}
