FROM ubuntu:24.04 AS lc0-builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    git \
    libeigen3-dev \
    libopenblas-dev \
    meson \
    ninja-build \
    pkg-config \
    python3 \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch v0.32.1 --recurse-submodules https://github.com/LeelaChessZero/lc0.git /tmp/lc0 && \
    cd /tmp/lc0 && \
    meson setup build --buildtype=release -Dblas=true -Dopenblas=true -Dgtest=false -Dnative_arch=false -Dc_args="-march=x86-64-v3" -Dcpp_args="-march=x86-64-v3" && \
    ninja -C build lc0

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    gzip \
    jq \
    libopenblas0 \
    python3 \
    python3-venv \
    tar \
    tmux \
    && rm -rf /var/lib/apt/lists/*

COPY --from=lc0-builder /tmp/lc0/build/lc0 /usr/local/bin/lc0
RUN chmod +x /usr/local/bin/lc0

RUN mkdir -p /tmp/sf19 && \
    curl -fsSL -L https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz -o /tmp/sf19/sf19.tar.gz && \
    tar -xzf /tmp/sf19/sf19.tar.gz -C /tmp/sf19 && \
    SF_BIN="$(find /tmp/sf19 -type f -name 'stockfish*' ! -name '*.tar.gz' | head -n 1)" && \
    test -n "$SF_BIN" && \
    install -m 0755 "$SF_BIN" /usr/local/bin/stockfish19 && \
    rm -rf /tmp/sf19

RUN mkdir -p /opt/chess/weights && \
    curl -fsSL -L https://storage.lczero.org/files/networks-contrib/LD2.pb.gz -o /opt/chess/weights/LD2.pb.gz && \
    gzip -t /opt/chess/weights/LD2.pb.gz

RUN python3 -m venv /opt/chess/venv && \
    /opt/chess/venv/bin/pip install --no-cache-dir --upgrade pip && \
    /opt/chess/venv/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    /opt/chess/venv/bin/pip install --no-cache-dir python-chess requests maia2

RUN mkdir -p /opt/chess/maia2_models && \
    /opt/chess/venv/bin/python -c 'from maia2 import model; model.from_pretrained(type="rapid", device="cpu", save_root="/opt/chess/maia2_models"); model.from_pretrained(type="blitz", device="cpu", save_root="/opt/chess/maia2_models")'

ENV PATH="/opt/chess/venv/bin:$PATH" \
    LC0_BIN="/usr/local/bin/lc0" \
    SF19_BIN="/usr/local/bin/stockfish19" \
    LC0_LD2_WEIGHTS="/opt/chess/weights/LD2.pb.gz" \
    MAIA2_SAVE_ROOT="/opt/chess/maia2_models"
