# uci-vijo-op

A small chess engine written from scratch in Rust. It speaks UCI, so any chess
program can run it. It needs one processor thread and 16 MB of hash memory. It
uses no GPU, no language model, no opening book, and no endgame tables.

## Build and run

```
cargo build --release
./uci-vijo-op.sh            # Windows: uci-vijo-op.cmd
```

The default build needs an x86-64 processor with AVX2 (about 2013 or newer).
For older ones: `RUSTFLAGS="-C target-cpu=x86-64" cargo build --release`. The
moves are the same, only slower.

| Command | What it does |
| --- | --- |
| `uci-vijo-op` | UCI mode |
| `uci-vijo-op bench` | Searches 14 fixed positions. The node total changes only when play changes. |
| `uci-vijo-op perft <depth> [fen]` | Counts legal move sequences |
| `uci-vijo-op selftest [net folder]` | Checks move counts, hash keys, and the network arithmetic. Compares with `reference.txt` in the net folder if it is there. |

| UCI option | Default | Meaning |
| --- | --- | --- |
| `Threads` | 1 | Search threads. Only 1 gives the same result every time. |
| `Hash` | 16 | Hash memory in MB |
| `UseNNUE` | true if a network is built in | Off: use the hand-written evaluation |
| `EvalFile` | empty | Load a network from a file instead of the built-in one |
| `Move Overhead` | 20 | Milliseconds kept back per move on a clock |
| `Clear Hash` | | Forget everything learned so far |

With one thread, `go nodes N` stops after exactly N nodes. From a fresh game,
the same position and N give the same move on every machine.

## Resources

| Item | Use |
| --- | --- |
| Threads | 1 |
| Hash | 16 MB |
| Total memory in use | 22 MB after a 200,000 node search |
| Program file | 0.5 MB, plus 0.4 MB when a network is built in |
| Speed | up to 990,000 positions per second on one AMD EPYC 7B12 core (hand-written evaluation) |
| GPU, language model, internet | none |

## How it works

- **Rules** (`board`, `movegen`, `attacks`, `zobrist`): legal moves only, checked
  against the six standard perft positions.
- **Search** (`search`, `picker`, `history`, `reductions`, `see`, `tt`): looks deeper step
  by step, tries the most promising moves first, and spends less time on
  unlikely ones.
- **Evaluation** (`eval`, `judge`, `weights`, `nnue`): `eval` is the single entry point. It uses
  the network when there is one, else the named features in `judge`, with the
  weights in `weights`.
- **Weights**: fitted on the engine's own games with `cargo run --release --features lab -- lab`
  (`gen`, `fit`, `match`, see `lab.rs`). No games, scores or values of other engines go in.
- **Reasons**: after each search it prints `info string COMMENT ...`: what the expected
  line wins or gives up, and which features change most. It comes from the
  evaluation itself, no language model.
- **Network**: if `net/vijo-op.nnue` exists at build time, it is built into the
  program. The file is exactly 401,936 bytes (format v1, see issue #160).
