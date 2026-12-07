# Unified GPU Lazy-Run Model Server (`ai-chess-gpu-runner`)

Dedicated GPU inference base image (`ghcr.io/marvijo-code/ai-chess-gpu-runner:latest`, `R0/mo` on GHCR) and unified lazy-loading HTTP server (`engines/gpu-runner/lazy_server.py`) for Linux CUDA 13 hosts (Colab Pro+ L4/A100 or GCP Spot L4).

## Why Lazy-Run

- **Zero `pip install` wait:** Python 3.12.12, CUDA 13, `vllm==0.27.1`, `flashinfer-python`, `torch`, `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `python-chess`, `huggingface_hub`, `cloudflared`, and `stockfish19` are pre-baked into the image.
- **Lean image (~8-10 GB):** Model weights are NOT baked into Docker layers. Weights are cached in external volumes (`HF_HOME=/cache/huggingface` and `CHESS_MODEL_CACHE=/cache/models`).
- **Safe 24 GB L4 VRAM switching:** Models load on first request. Switching models (`queen_pawn-8` <-> `qwen3-4b`) unloads the previous model, runs `gc.collect()`, and calls `torch.cuda.empty_cache()` first.

## Endpoints

- `GET /health` (and `/healthz`): Open status check returning `loaded_model`, `available_models`, `cuda_available`, `device`, and `cache_dir` (never leaks auth token).
- `POST /load`: Pre-warms a model on demand (`{"model": "queen_pawn-8" | "qwen3-4b", "lora_dir": "/cache/models/my-lora"}`).
- `POST /unload`: Unloads the active model and frees CUDA VRAM.
- `POST /move`: Chess move inference routed to `"model"` (defaults to `--default-model` / `queen_pawn-8`). Returns HTTP `422` on illegal moves or Queen `random_legal_fallback`.
- `POST /v1/chat/completions`: OpenAI-compatible chat completions routed to `qwen3-4b` (with optional `lora_dir`).

## Auth

Set `--auth-token` or `GPU_RUNNER_TOKEN` (also accepts `QUEEN_AUTH_TOKEN`). Protected `POST` endpoints accept either `X-Queen-Token: <token>` or `Authorization: Bearer <token>` using constant-time comparison.

## Quick Run (Docker)

```bash
docker run --rm --gpus all -p 8787:8787 \
  -v /path/to/cache:/cache \
  -e GPU_RUNNER_TOKEN="your-secret" \
  ghcr.io/marvijo-code/ai-chess-gpu-runner:latest
```
