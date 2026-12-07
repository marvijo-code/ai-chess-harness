FROM nvidia/cuda:13.0.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    gzip \
    jq \
    tar \
    tmux \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -L https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && \
    chmod 0755 /usr/local/bin/cloudflared

RUN mkdir -p /tmp/sf19 && \
    curl -fsSL -L https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz -o /tmp/sf19/sf19.tar.gz && \
    tar -xzf /tmp/sf19/sf19.tar.gz -C /tmp/sf19 && \
    SF_BIN="$(find /tmp/sf19 -type f -name 'stockfish*' ! -name '*.tar.gz' | head -n 1)" && \
    test -n "$SF_BIN" && \
    install -m 0755 "$SF_BIN" /usr/local/bin/stockfish19 && \
    rm -rf /tmp/sf19

RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh && \
    uv venv /opt/chess/venv --python 3.12.12

RUN curl -fsSL https://huggingface.co/princeton-nlp/queen_pawn-8/raw/main/requirements-inference.txt -o /tmp/requirements-inference.txt && \
    uv pip install --no-cache --python /opt/chess/venv/bin/python -r /tmp/requirements-inference.txt && \
    uv pip install --no-cache --python /opt/chess/venv/bin/python peft trl accelerate bitsandbytes datasets && \
    rm -rf /tmp/requirements-inference.txt /root/.cache

RUN mkdir -p /cache/huggingface /cache/models /opt/ai-chess/engines /opt/ai-chess/tools

COPY engines/queen-competitor/ /opt/ai-chess/engines/queen-competitor/
COPY engines/ai-natural-neon/ /opt/ai-chess/engines/ai-natural-neon/
COPY engines/gpu-runner/ /opt/ai-chess/engines/gpu-runner/
COPY tools/ /opt/ai-chess/tools/

ENV PATH="/opt/chess/venv/bin:$PATH" \
    HF_HOME="/cache/huggingface" \
    CHESS_MODEL_CACHE="/cache/models" \
    SF19_BIN="/usr/local/bin/stockfish19" \
    VLLM_ENABLE_V1_MULTIPROCESSING="0" \
    VLLM_DISABLE_REQUEST_ID_RANDOMIZATION="1" \
    PYTHONUNBUFFERED="1"

WORKDIR /opt/ai-chess

EXPOSE 8787

ENTRYPOINT ["/opt/chess/venv/bin/python", "/opt/ai-chess/engines/gpu-runner/lazy_server.py", "--host", "0.0.0.0", "--port", "8787"]
