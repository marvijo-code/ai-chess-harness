#!/usr/bin/env bash
# Starts (or continues) a long training run as a low-priority systemd user unit.
# Usage: run-long.sh DATA OUT_DIR POSITIONS SECONDS [THREADS] [MAX_THREADS] [YIELD_TO]
set -euo pipefail
data=$(realpath "$1"); positions=$3; seconds=$4
mkdir -p "$2"; out=$(realpath "$2")
threads=${5:-2}; max_threads=${6:-$threads}; yield_to=${7:-}
bin=${CARGO_TARGET_DIR:-$(dirname "$0")/target}/release/vijo-op-trainer
# Run a copy, so a rebuild cannot disturb the running job.
[ -e "$out/trainer" ] || cp "$bin" "$out/trainer"
args=(train --data "$data" --out "$out" --positions "$positions" --seconds "$seconds"
      --threads "$threads" --max-threads "$max_threads")
[ -z "$yield_to" ] || args+=(--yield-to "$yield_to")
# The trainer stops itself at the deadline. RuntimeMaxSec is the backstop.
systemd-run --user --unit=vijo-op-trainer --collect \
  -p Nice=19 -p MemoryMax=2G -p RuntimeMaxSec=$((seconds + 600)) \
  -p Restart=on-failure -p RestartSec=15 -p StartLimitIntervalSec=4h -p StartLimitBurst=5 \
  -p StandardOutput="append:$out/train.log" -p StandardError="append:$out/train.log" \
  "$out/trainer" "${args[@]}"
echo "progress: $out/progress.json   done marker: $out/DONE"
