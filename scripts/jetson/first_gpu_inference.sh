#!/usr/bin/env bash
# Reconstructed from the successful Day 1 command, not claimed as its original file.
set -euo pipefail
export PATH="/usr/local/cuda/bin:$PATH"
work="${QWEN_WORK:-$HOME/qwen-jetson}"
mkdir -p "$work/logs"
"$work/llama.cpp/build/bin/llama-cli" \
    -m "$work/models/qwen-q4.gguf" \
    -ngl 99 -c 2048 -b 512 -ub 128 -t 4 -n 128 \
    --seed 42 --temp 0 --single-turn --perf \
    -p '请用三句话解释模型量化，并说明它的一项优点。' \
    2>&1 | tee "$work/logs/first_q4_gpu_$(date +%Y%m%d_%H%M%S).txt"
