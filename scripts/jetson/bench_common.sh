#!/usr/bin/env bash
# Reusable form of the commands used on 2026-11-30; existing runs predate this file.
# Usage: bash scripts/jetson/bench_common.sh jetson|rtx3090
set -euo pipefail

platform="${1:-}"
export PATH="/usr/local/cuda/bin:$PATH"
case "$platform" in
    jetson)
        work="${QWEN_WORK:-$HOME/qwen-jetson}"
        src="${QWEN_LLAMA_SRC:-$work/llama.cpp}"
        models="${QWEN_MODELS:-$work/models}"
        output="${QWEN_OUTPUT_ROOT:-$work/results}"
        prefix="common_15w"
        ;;
    rtx3090)
        work="${QWEN_REPO:-/root/rivermind-fs}"
        src="${QWEN_LLAMA_SRC:-$work/llama.cpp}"
        models="${QWEN_MODELS:-/root/rivermind-data/models}"
        output="${QWEN_OUTPUT_ROOT:-$work/results/hardware_comparison/rtx3090}"
        prefix="run"
        ;;
    *) echo "Usage: bash $0 jetson|rtx3090" >&2; exit 2 ;;
esac

bench="$src/build/bin/llama-bench"
[[ -x "$bench" ]] || { echo "Missing executable: $bench" >&2; exit 1; }
for tag in q4 q8 f16; do
    [[ -f "$models/qwen-${tag}.gguf" ]] || { echo "Missing model: $models/qwen-${tag}.gguf" >&2; exit 1; }
done
mkdir -p "$output"
run_dir="$(mktemp -d "$output/${prefix}_$(date +%Y%m%d_%H%M%S)_XXXX")"
cp -- "$0" "$run_dir/bench_common_used.sh"

expected_commit="f477f795cb071baf5b8af6488378366a72034ac4"
if [[ "$platform" == jetson ]]; then
    command -v tegrastats >/dev/null
    sudo nvpmodel -q > "$run_dir/power_mode.txt"
    cat "$run_dir/power_mode.txt"
    grep -q '15W' "$run_dir/power_mode.txt" || { echo "Expected current 15W mode; no mode was changed." >&2; exit 1; }
    [[ -s "$work/logs/llama_commit.txt" ]] || { echo "Missing retained source revision." >&2; exit 1; }
    commit="$(tr -d '\r\n' < "$work/logs/llama_commit.txt")"
else
    commit="$(git -C "$src" rev-parse HEAD)"
fi
[[ "$commit" == "$expected_commit" ]] || { echo "Source revision differs: $commit" >&2; exit 1; }

{
    date -Is
    uname -a
    printf 'source_revision=%s\n' "$commit"
    free -h
    if [[ "$platform" == rtx3090 ]]; then nvidia-smi; fi
} > "$run_dir/environment.txt" 2>&1

# Keep checksums for future runs. Existing imported runs do not contain these.
sha256sum "$models/qwen-q4.gguf" "$models/qwen-q8.gguf" "$models/qwen-f16.gguf" \
    > "$run_dir/models.sha256"
"$bench" --help > "$run_dir/bench_help.txt" 2>&1
fa_off=off
if grep -Eq -- '--flash-attn.*0.*1' "$run_dir/bench_help.txt"; then fa_off=0; fi

monitor_pid=""
cleanup() {
    if [[ -n "$monitor_pid" ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
        monitor_pid=""
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for tag in q4 q8 f16; do
    echo "Starting: $tag"
    date -Is > "$run_dir/${tag}_start.txt"
    free -h > "$run_dir/${tag}_memory_before.txt"
    if [[ "$platform" == jetson ]]; then
        tegrastats --interval 500 > "$run_dir/${tag}_tegrastats.log" 2>&1 &
        monitor_pid=$!
        sleep 2
        if ! kill -0 "$monitor_pid" 2>/dev/null; then
            cat "$run_dir/${tag}_tegrastats.log" >&2
            exit 1
        fi
    fi
    command_args=("$bench" -m "$models/qwen-${tag}.gguf" -ngl 99 -t 4
                  -b 512 -ub 128 -ctk f16 -ctv f16 -fa "$fa_off"
                  -p 128,512 -n 64 -r 5 -v -o json)
    printf '%q ' "${command_args[@]}" > "$run_dir/${tag}_command.txt"
    printf '\n' >> "$run_dir/${tag}_command.txt"
    if "${command_args[@]}" > "$run_dir/${tag}_bench.json" 2> "$run_dir/${tag}_bench.log"; then
        echo "Completed: $tag"
    else
        tail -n 50 "$run_dir/${tag}_bench.log" >&2
        exit 1
    fi
    cleanup
    date -Is > "$run_dir/${tag}_end.txt"
    python3 - "$run_dir/${tag}_bench.json" "$tag" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    rows = json.load(f)
for row in rows:
    test = f"PP{row['n_prompt']}" if row["n_prompt"] else f"TG{row['n_gen']}"
    print(f"{sys.argv[2]:4} {test:6} {row['avg_ts']:.2f} +/- {row['stddev_ts']:.2f} tokens/s")
PY
    grep -Ei 'offload|CUDA.*buffer|using device' "$run_dir/${tag}_bench.log" || true
done
echo "Results: $run_dir"
