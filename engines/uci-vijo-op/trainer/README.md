# uci-vijo-op network trainer

Trains the small evaluation network of `uci-vijo-op` on an ordinary CPU and writes
`../net/vijo-op.nnue`. No GPU, no paid compute, no starting weights from any other engine.

## The network

768 inputs per side, 256 hidden values per side, 8 output groups chosen by piece count.
Own king on files e-h mirrors the board left to right. Activation is a squared clamp (SCReLU).
200,968 numbers, 401,936 bytes, no header. The exact layout is in issue #160.

## Data

- File: `test80-2024-06-jun-2tb7p.min-v2.v6.binpack.zst` from
  <https://huggingface.co/datasets/linrock/test80-2024>. Only the first 1 GB (1,073,741,824
  bytes) is downloaded. The cut-off end is ignored.
- What it is: positions from Leela Chess Zero self-play games, scored again by Stockfish.
  So the targets come from Stockfish searches. The weights and all training code are ours.
- Licence: Leela Chess Zero training data is published under the
  [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/odbl-10.txt), as the
  Stockfish README states. The Hugging Face page itself names no licence.
- The data is not in this repository. Only the net and five reference evaluations are.

Skipped positions: side to move in check, best move is a capture or promotion, score beyond
3000, first 16 half-moves of a game. About half of the positions remain.

The first 8 chunks (about 8 MB) are only for validation and are never trained on. One more chunk
is thrown away, so a game that crosses the border cannot leak into training.

## Training

- Target: 75% `sigmoid(score / 400)` plus 25% game result. Loss: squared error.
- AdamW, batch 16,384, learning rate 0.001 falling to 0.00001 on a cosine curve.
- Shuffle pool of 12 million positions (384 MB).
- Weights are clipped to 1.98, so every value fits a 16-bit integer.
- The exported net is a running average of the weights.
- Plain rounding moves scores by about 6 points on average. The export step picks the up or down
  rounding of each output weight that stays closest to the float net on 60,000 training positions.

## Results

The net in `../net/` is an early one, taken 14 minutes into the first long run.

| Item | Value |
| --- | --- |
| Usable positions in the 1 GB | about 206 million |
| Positions trained (visits) | 369,524,736 (about 1.8 passes) |
| Time since start | 14 minutes, including two restarts |
| Speed | about 500,000 positions per second, 2 threads, on a shared 4-thread AMD EPYC 7B12 |
| Peak RAM | 530 MB |
| Cost | R0 |
| Validation loss, start | 0.031966 |
| Validation loss, this net | 0.015992 (131,072 held-out positions) |
| Integer net against float net | mean 3.98, 99% within 15.55, worst 22.36 points (1000 held-out positions) |
| Loss added by rounding | 0.000003 (20,000 held-out positions) |
| SHA-256 | `fbb4025396b41f47...` |

One point is one score unit of the data (400 points = 73% expected score). A missing queen is
about 1350 points in this net.

The long run continues to 3 billion visits. Its net comes in a later change. Playing strength is not
measured here.

## Repeat it

Needs Rust, a C compiler (for zstd), a CPU with AVX2, 2 GB of free RAM and 2 GB of disk.

```bash
cd engines/uci-vijo-op/trainer
export CARGO_TARGET_DIR=~/.cache/vijo-op-trainer-target
mkdir -p ~/vijo-op/data
DATA=~/vijo-op/data/t80-2024-06.part.zst

# 1. First 1 GB of the data
curl -L --fail -r 0-1073741823 -o "$DATA" \
  https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-06-jun-2tb7p.min-v2.v6.binpack.zst

# 2. Build, and check the gradients against finite differences
cargo build --release --locked
BIN=$CARGO_TARGET_DIR/release/vijo-op-trainer
$BIN gradcheck --data "$DATA"

# 3. Train in the background: 3 billion visits or 3 hours, whichever comes first.
#    2 threads, 3 once no program with "chilledcat-v15" in its path has run for 5 minutes.
./run-long.sh "$DATA" ~/vijo-op/run1 3000000000 10800 2 3 chilledcat-v15
cat ~/vijo-op/run1/progress.json

# 4. Any checkpoint can be exported and checked, also while training runs
$BIN export --data "$DATA" --checkpoint ~/vijo-op/run1/latest.ckpt \
  --net ../net/vijo-op.nnue --reference ../net/reference.txt
```

When training ends, the run folder holds `vijo-op.nnue`, `reference.txt` and a `DONE` file.
After a crash the unit restarts and continues from `latest.ckpt`. The deadline does not move.
Stop it with `systemctl --user stop vijo-op-trainer`. Run `run-long.sh` with the same folder to
continue. A new training needs a new folder.

`../net/reference.txt` holds five positions with the evaluation the trainer computes from the
exported file. The engine must give the same numbers. The unit is the score unit of the data.

## Licence of this tool

The binpack reader [`sfbinpack`](https://crates.io/crates/sfbinpack) 0.6.5 is GPL-3.0, so this
trainer is GPL-3.0 as well. It is a separate program: the engine does not link it or contain any
code from it.
