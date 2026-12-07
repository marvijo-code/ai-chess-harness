# Queen Competitor Adapter (`princeton-nlp/queen_pawn-8`)

Tournament adapter for **Queen** (`arXiv:2610.03695`) built as a persistent GPU HTTP inference server plus a thin zero-GPU UCI wrapper.

## Hardware & Runtime Requirements

- **OS:** Linux with CUDA 13 (`uv pip sync requirements-inference.txt`, Python `3.12.12`).
- **GPU:** **NVIDIA L4 (24 GB)**, **A100 (40/80 GB)**, or **H100 (80 GB)** with native `bfloat16` support.
  - Colab T4 (16 GB, Turing) is **not** supported because T4 lacks native `bfloat16` hardware support.
  - CPU-only hosts are **not** supported.
- **Recommended Time Control:** `5+5` or `10+5` increment on L4 (`~8-20s/move` for 400-840 tokens), or `5+0` only on A100 (`~4-8s/move`).

## Files

- `queen_server.py`: Persistent `ThreadingHTTPServer` loading `princeton-nlp/queen_pawn-8` once via `ChessFlamingoGenerator(..., max_num_seqs=1, gpu_memory_utilization=0.72, enforce_eager=True, use_v1_vllm=True)`.
  - `GET /healthz`: Returns model, device, and `bfloat16` status.
  - `POST /move`: Runs inference, decodes POV tokens to human chess prose, and strictly rejects `random_legal_fallback` or illegal moves with `HTTP 422`.
- `queen_uci.py`: Zero-GPU UCI wrapper (`uci`, `isready`, `ucinewgame`, `setoption`, `position`, `go`, `stop`, `quit`).
  - Options / env vars: `ServerUrl` (`QUEEN_SERVER_URL`), `ThinkingFile` (`NEON_THINKING_FILE`), `RequestTimeoutSec` (`QUEEN_TIMEOUT_SEC`), `MaxTokens` (`QUEEN_MAX_TOKENS`).
  - Reconstructs chronological prior FEN `history`, emits `info string THINKING_B64 ...` and `info string COMMENT ...`, writes decoded analysis to `ThinkingFile`, and emits `bestmove 0000` with `info string engine failure: ...` on any error or fallback.
- `setup_queen.sh`: Reproducible Linux CUDA 13 / Colab Pro+ setup and server launch script.

## Quick Start

1. On the GPU host (Colab Pro+ or GCP Spot L4):
   ```bash
   bash engines/queen-competitor/setup_queen.sh
   ```
2. On the tournament runner host:
   ```bash
   export QUEEN_SERVER_URL="http://127.0.0.1:8787"
   python engines/queen-competitor/queen_uci.py
   ```
