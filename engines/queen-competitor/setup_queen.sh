#!/usr/bin/env bash
set -euo pipefail

# Setup and launch Queen (princeton-nlp/queen_pawn-8) on Linux CUDA 13 (Colab Pro+ L4/A100 or GCP Spot L4).
MODEL_ID="${QUEEN_MODEL_DIR:-princeton-nlp/queen_pawn-8}"
WORK_DIR="${QUEEN_WORK_DIR:-$HOME/queen-competitor}"
VENV_DIR="$WORK_DIR/.venv"
MODEL_DIR="$WORK_DIR/queen_pawn-8"
PORT="${QUEEN_PORT:-8787}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$WORK_DIR"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -d "$VENV_DIR" ]; then
  uv venv "$VENV_DIR" --python 3.12.12
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

uv pip install --upgrade huggingface_hub
hf download "$MODEL_ID" --local-dir "$MODEL_DIR"

if [ -f "$MODEL_DIR/requirements-inference.txt" ]; then
  uv pip sync "$MODEL_DIR/requirements-inference.txt"
fi

export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
export PYTHONPATH="$MODEL_DIR:${PYTHONPATH:-}"

exec python "$SCRIPT_DIR/queen_server.py" \
  --model-dir "$MODEL_DIR" \
  --host 0.0.0.0 \
  --port "$PORT"
