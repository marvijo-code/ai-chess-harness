# uci-vijo-neo

Ultra-lean, pure C++20 single-binary UCI chess engine built from scratch with zero external dependencies.

## Features (v0.1.0)

- 64-bit magic bitboards with exact legal move generation and verified Perft
- Deterministic SplitMix64 Zobrist hashing with separate pawn-structure key
- 16-byte TT entries in 64-byte cache-line buckets with generation aging and mate ply normalization
- Tapered MG/EG evaluation: PeSTO piece values and PSTs, cached 1 MB pawn hash table, safe mobility, king safety, structural terms, endgame scaling, and mop-up
- Modern alpha-beta search: iterative deepening, aspiration windows, PVS, quiescence search, staged move ordering (TT, SEE captures + capture history, killers, countermoves, butterfly + 1-ply/2-ply continuation history), RFP, razoring, NMP, ProbCut, IIR, LMP, futility, SEE pruning, logarithmic LMR, check extensions, and singular extensions with multi-cut
- Adaptive time management with move overhead and single-legal-move fast reply
- Full UCI interface with live RSS telemetry (`info string vijo_neo ...`), `perft <d>`, and `bench`

## Build

Linux / macOS:
```bash
make -j2
./bin/uci-vijo-neo bench
```

Windows (PowerShell):
```powershell
.\build.ps1
.\bin\uci-vijo-neo.exe bench
```

Or invoke via wrapper:
- POSIX: `./uci-vijo-neo.sh`
- Windows: `uci-vijo-neo.cmd`

## UCI Options

- `Hash` (spin, default `16`, range `1..1024` MB)
- `Threads` (spin, default `1`, range `1..64`)
- `Move Overhead` (spin, default `20`, range `0..5000` ms)
- `EvalFile` (string, optional external evaluation hook)
