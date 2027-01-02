#!/bin/sh
# Starts a built engine. Build once with: cargo build --release
here=$(cd "$(dirname "$0")" && pwd)
for exe in \
    "$UCI_VIJO_OP_BIN" \
    "$here/bin/uci-vijo-op" \
    "$here/target/release/uci-vijo-op" \
    "${CARGO_TARGET_DIR:-$HOME/.cache/vijo-op-target}/release/uci-vijo-op" \
    "$HOME/vijo-op/bin/uci-vijo-op"
do
    if [ -n "$exe" ] && [ -x "$exe" ]; then
        exec "$exe" "$@"
    fi
done
echo "uci-vijo-op is not built. Run: cd $here && cargo build --release" >&2
exit 1
