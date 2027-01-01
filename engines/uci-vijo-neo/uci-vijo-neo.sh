#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$DIR/bin/uci-vijo-neo"

if [ ! -x "$BIN" ]; then
    nice -n 19 make -C "$DIR" -j2 >/dev/null
fi

exec "$BIN" "$@"
