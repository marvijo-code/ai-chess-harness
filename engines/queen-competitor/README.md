# Queen Competitor Adapter (`princeton-nlp/queen_pawn-8`)

Tournament adapter for **Queen** (`arXiv:2610.03695`) built as a persistent GPU HTTP inference server plus a thin zero-GPU UCI wrapper.

## Hardware & Runtime Requirements

- **OS:** Linux with CUDA 13 (`uv pip sync requirements-inference.txt`, Python `3.12.12`).
- **GPU:** **NVIDIA L4 (24 GB)**, **A100 (40/80 GB)**, or **H100 (80 GB)** with native `bfloat16` support.
  - Colab T4 (16 GB, Turing) is **not** supported because T4 lacks native `bfloat16` hardware support.
  - CPU-only hosts are **not** supported.
- **Recommended Time Control:** `5+0` or `5+5` on L4 with W4A16 + INT4 xattn (`~86 tok/s`, `~4-7s/move` for 350-600 tokens, `2.26 GiB` weights VRAM vs `47.7 tok/s` / `12.0s` FP8), or A100 (`~4-6s/move`).

## Files

- `quantize_queen.py`: Reproducible W4A16 Marlin-compatible 4-bit quantizer for `princeton-nlp/queen_pawn-8`. Quantizes the 252 `SmolLM3-3B` decoder linear layers into `compressed-tensors` `pack-quantized` format (`--group-size 64|128`, per-group MSE scale clipping `--clip-grid 12`), keeps `lc0/`, embeddings, norms, and `lm_head` in `bfloat16`, and copies/symlinks all Queen runtime assets (`lc0/`, `xattn.pt`, `inference_config.json`, `models/`, `utils/`, tokenizer, Python scripts) into a drop-in quantized checkpoint directory.
- `queen_server.py`: Persistent `ThreadingHTTPServer` loading `princeton-nlp/queen_pawn-8` (BF16 or pre-quantized W4A16) via `ChessFlamingoGenerator(..., max_num_seqs=1, gpu_memory_utilization=0.72, use_v1_vllm=True)` with graph-safe cross-attention CUDA graphs (`enforce_eager=False`), `--quantization auto|w4a16|int4|fp8|none` (auto-detecting `quantization_config` in `config.json` without overriding to `fp8`), `--xattn-quant auto|fp8|int8|int4|none` (graph-safe decode-path `DenseXAttnInfer` quantization keeping `W_K`/`W_V` in `bfloat16`), and `--fast-stop-after best_move|critical_line`.
  - `GET /health` / `GET /healthz`: Returns model, device, `bfloat16` dtype, `quantization`, `xattn_quant`, `cuda_graphs`, and `fast_stop_after` status.
  - `POST /move` and `POST /move-stream`: Runs inference, streams decoded POV tokens as NDJSON, and strictly rejects `random_legal_fallback` or illegal moves with `HTTP 422`.
- `queen_uci.py`: Zero-GPU UCI wrapper (`uci`, `isready`, `ucinewgame`, `setoption`, `position`, `go`, `stop`, `quit`).
  - Options / env vars: `ServerUrl` (`QUEEN_SERVER_URL`), `ThinkingFile` (`NEON_THINKING_FILE`), `RequestTimeoutSec` (`QUEEN_TIMEOUT_SEC`), `MaxTokens` (`QUEEN_MAX_TOKENS`).
  - Reconstructs chronological prior FEN `history`, emits `info string THINKING_B64 ...` and `info string COMMENT ...`, writes decoded analysis to `ThinkingFile`, and emits `bestmove 0000` with `info string engine failure: ...` on any error or fallback.
- `setup_queen.sh`: Reproducible Linux CUDA 13 / Colab Pro+ setup and server launch script.

## Quick Start

1. Quantize the decoder to W4A16 Marlin 4-bit on an NVIDIA L4/A100 GPU host (~20s):
   ```bash
   python engines/queen-competitor/quantize_queen.py \
     --src-dir /content/queen/queen_pawn-8 \
     --dst-dir /content/queen/queen_pawn-8-w4a16 \
     --group-size 64
   ```
2. Launch `queen_server.py` against the quantized checkpoint:
   ```bash
   python engines/queen-competitor/queen_server.py \
     --model-dir /content/queen/queen_pawn-8-w4a16 \
     --quantization auto \
     --xattn-quant auto \
     --host 0.0.0.0 \
     --port 8787
   ```
3. On the tournament runner host:
   ```bash
   export QUEEN_SERVER_URL="http://127.0.0.1:8787"
   python engines/queen-competitor/queen_uci.py
   ```
