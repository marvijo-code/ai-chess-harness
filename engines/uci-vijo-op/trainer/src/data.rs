//! Streams positions out of a zstd-compressed binpack, filters them and shuffles them.

use sfbinpack::chess::{color::Color, piecetype::PieceType, position::Position, r#move::MoveType};
use sfbinpack::{ChunkReader, TrainingDataEntry};
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};

/// The first chunks (about 1 MB each) are validation only. Training never sees them.
pub const VAL_CHUNKS: u64 = 8;
/// One more chunk is dropped so a game cut by a chunk border cannot leak into training.
pub const FIRST_TRAIN_CHUNK: u64 = VAL_CHUNKS + 1;
const MAX_CHUNK: usize = 16 << 20;
const MIN_PLY: u16 = 16;
const MAX_SCORE: i16 = 3000;

/// One position, seen from the side to move: own pieces are colour 0 and the
/// board is flipped vertically when Black is to move.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Rec {
    pub occ: u64,
    /// 4 bits per piece in ascending square order: type | colour << 3.
    pub pieces: [u8; 16],
    pub score: i16,
    pub result: i8,
    pub own_king: u8,
    pub opp_king: u8,
}

impl Rec {
    pub fn from_position(pos: &Position, score: i16, result: i16) -> Rec {
        let stm = pos.side_to_move();
        let flip = if stm == Color::White { 0 } else { 56 };
        let occ = pos.occupied().bits();
        let mut r = Rec {
            occ: if flip == 0 { occ } else { occ.swap_bytes() },
            score,
            result: result as i8,
            ..Rec::default()
        };
        let mut bits = r.occ;
        let mut i = 0;
        while bits != 0 && i < 32 {
            let sq = bits.trailing_zeros();
            bits &= bits - 1;
            let pc = pos.piece_at(sfbinpack::chess::coords::Square::new(sq ^ flip));
            let colour = (pc.color() != stm) as u8;
            let kind = pc.piece_type().ordinal();
            if kind == PieceType::King.ordinal() {
                if colour == 0 {
                    r.own_king = sq as u8;
                } else {
                    r.opp_king = sq as u8;
                }
            }
            r.pieces[i / 2] |= (kind | colour << 3) << (4 * (i % 2));
            i += 1;
        }
        r
    }

    /// Writes the active inputs for both perspectives, returns the piece count.
    #[inline(always)]
    pub fn features(&self, own: &mut [u16; 32], opp: &mut [u16; 32]) -> usize {
        let own_flip = if self.own_king & 7 >= 4 { 7 } else { 0 };
        let opp_flip = 56 ^ if self.opp_king & 7 >= 4 { 7 } else { 0 };
        let mut bits = self.occ;
        let mut n = 0;
        while bits != 0 && n < 32 {
            let sq = bits.trailing_zeros() as u16;
            bits &= bits - 1;
            let pc = (self.pieces[n / 2] >> (4 * (n % 2))) as u16;
            let (kind, colour) = (pc & 7, pc >> 3 & 1);
            own[n] = colour * 384 + kind * 64 + (sq ^ own_flip);
            opp[n] = (1 - colour) * 384 + kind * 64 + (sq ^ opp_flip);
            n += 1;
        }
        n
    }
}

/// Quiet, settled positions only.
fn keep(e: &TrainingDataEntry) -> bool {
    if e.ply < MIN_PLY || e.score.unsigned_abs() > MAX_SCORE as u16 {
        return false;
    }
    let quiet = match e.mv.mtype() {
        MoveType::Normal => e.pos.piece_at(e.mv.to()).piece_type() == PieceType::None,
        MoveType::Castle => true,
        MoveType::Promotion | MoveType::EnPassant => false,
    };
    quiet
        && (2..=32).contains(&e.pos.occupied().count())
        && !e.pos.is_checked(e.pos.side_to_move())
}

/// Reads whole chunks in order. A cut-off download simply ends the pass.
struct ChunkStream {
    path: PathBuf,
    input: zstd::stream::read::Decoder<'static, BufReader<File>>,
    next: u64,
}

impl ChunkStream {
    fn open(path: &Path) -> io::Result<Self> {
        let input = zstd::stream::read::Decoder::new(File::open(path)?)?;
        Ok(ChunkStream { path: path.to_owned(), input, next: 0 })
    }

    fn rewind(&mut self) -> io::Result<()> {
        *self = Self::open(&self.path)?;
        Ok(())
    }

    /// Ok(false) means the end of the (possibly truncated) stream.
    fn read(&mut self, buf: &mut Vec<u8>) -> io::Result<bool> {
        let mut head = [0u8; 8];
        match self.input.read_exact(&mut head) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(false),
            Err(e) => return Err(e),
        }
        let size = u32::from_le_bytes(head[4..].try_into().unwrap()) as usize;
        if &head[..4] != b"BINP" || size > MAX_CHUNK {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a binpack chunk"));
        }
        buf.resize(size, 0);
        match self.input.read_exact(buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(false),
            Err(e) => return Err(e),
        }
        self.next += 1;
        Ok(true)
    }
}

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
    /// Uniform in -1..1.
    pub fn signed(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 23) as f32 - 1.0
    }
}

/// Endless shuffled stream of training positions.
pub struct Loader {
    stream: ChunkStream,
    chunk: Vec<u8>,
    reader: ChunkReader,
    pool: Vec<Rec>,
    rng: Rng,
    pub epoch: u64,
    pub raw: u64,
    pub kept: u64,
    pub bad_chunks: u64,
}

impl Loader {
    /// `epoch` and `chunk` say where to continue after a restart.
    pub fn new(path: &Path, pool: usize, seed: u64, epoch: u64, chunk: u64) -> io::Result<Self> {
        let mut l = Loader {
            stream: ChunkStream::open(path)?,
            chunk: Vec::new(),
            reader: ChunkReader::default(),
            pool: Vec::with_capacity(pool),
            rng: Rng(seed),
            epoch,
            raw: 0,
            kept: 0,
            bad_chunks: 0,
        };
        let mut skipped = Vec::new();
        while l.stream.next < chunk.max(FIRST_TRAIN_CHUNK) {
            if !l.stream.read(&mut skipped)? {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "data file too short"));
            }
        }
        while l.pool.len() < pool {
            let r = l.pull()?;
            l.pool.push(r);
        }
        Ok(l)
    }

    pub fn chunk_index(&self) -> u64 {
        self.stream.next
    }

    fn pull(&mut self) -> io::Result<Rec> {
        loop {
            while self.reader.has_next(&self.chunk) {
                // A damaged chunk may panic inside the parser: drop it, keep training.
                let (reader, chunk) = (&mut self.reader, &self.chunk);
                let entry = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let e = reader.next(chunk);
                    (keep(&e), e)
                }));
                self.raw += 1;
                match entry {
                    Ok((true, e)) => {
                        self.kept += 1;
                        return Ok(Rec::from_position(&e.pos, e.score, e.result));
                    }
                    Ok(_) => {}
                    Err(_) => {
                        self.bad_chunks += 1;
                        if self.bad_chunks > 100 {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "too many bad chunks"));
                        }
                        break;
                    }
                }
            }
            if !self.stream.read(&mut self.chunk)? {
                if self.stream.next <= FIRST_TRAIN_CHUNK {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "no training chunks"));
                }
                self.epoch += 1;
                self.stream.rewind()?;
                while self.stream.next < FIRST_TRAIN_CHUNK {
                    self.stream.read(&mut self.chunk)?;
                }
                self.stream.read(&mut self.chunk)?;
            }
            self.reader = ChunkReader::default();
        }
    }

    /// Swaps fresh positions into random pool slots and hands out the old ones.
    pub fn fill(&mut self, batch: &mut Vec<Rec>, size: usize) -> io::Result<()> {
        batch.clear();
        for _ in 0..size {
            let fresh = self.pull()?;
            let slot = self.rng.below(self.pool.len());
            batch.push(std::mem::replace(&mut self.pool[slot], fresh));
        }
        Ok(())
    }
}

/// The first `n` training positions, for fitting the rounding. Never validation data.
pub fn calibration(path: &Path, n: usize) -> io::Result<Vec<Rec>> {
    // Every 20th position, so one game cannot dominate.
    let mut loader = Loader::new(path, 1, 0, 0, 0)?;
    (0..n * 20).step_by(20).map(|_| (0..20).map(|_| loader.pull()).last().unwrap()).collect()
}

/// The fixed held-out slice: the same `n` positions every time.
pub fn validation(path: &Path, n: usize) -> io::Result<Vec<(Position, Rec)>> {
    let mut stream = ChunkStream::open(path)?;
    let (mut chunk, mut rng, mut seen) = (Vec::new(), Rng(160), 0usize);
    let mut out: Vec<(Position, Rec)> = Vec::with_capacity(n);
    while stream.next < VAL_CHUNKS && stream.read(&mut chunk)? {
        let mut reader = ChunkReader::default();
        while reader.has_next(&chunk) {
            let e = reader.next(&chunk);
            if !keep(&e) {
                continue;
            }
            seen += 1;
            let item = (e.pos, Rec::from_position(&e.pos, e.score, e.result));
            if out.len() < n {
                out.push(item);
            } else {
                let j = rng.below(seen);
                if j < n {
                    out[j] = item;
                }
            }
        }
    }
    if out.len() < n {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "validation slice too small"));
    }
    Ok(out)
}
