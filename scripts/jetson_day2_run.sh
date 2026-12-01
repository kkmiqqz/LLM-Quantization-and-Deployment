#!/usr/bin/env bash
# Reproduce one selected task on Jetson. Does not switch power modes or reboot.
set -euo pipefail

usage() {
    printf 'Usage: bash scripts/jetson_day2_run.sh TASK MODE_WATTS\n'
    printf 'TASK: cpu_gpu | context | power | sustained\n'
    printf 'MODE_WATTS: 10 | 15 | 20 (must already be active)\n'
    printf 'Optional: JETSON_PROJECT_DIR, DAY2_OUTPUT_DIR\n'
}
if [[ "${1:-}" == "--help" ]]; then usage; exit 0; fi
if [[ "$#" -ne 2 ]]; then usage; exit 2; fi
task="$1"
mode_watts="$2"
case "$task" in cpu_gpu|context|power|sustained) ;; *) usage; exit 2;; esac
case "$mode_watts" in 10|15|20) ;; *) usage; exit 2;; esac
if [[ "$task" == sustained && "$mode_watts" != 20 ]]; then
    printf 'The recorded sustained protocol uses 20W.\n' >&2; exit 2
fi

project_dir="${JETSON_PROJECT_DIR:-$HOME/qwen-jetson}"
bench="$project_dir/llama.cpp/build/bin/llama-bench"
model="$project_dir/models/qwen-q4.gguf"
[[ -x "$bench" && -f "$model" ]] || { printf 'Missing binary/model.\n' >&2; exit 1; }
mode_status="$(sudo nvpmodel -q)"
if ! grep -Fxq "NV Power Mode: ${mode_watts}W" <<< "$mode_status"; then
    printf '%s\nRequested mode is not active; no mode changes were made.\n' "$mode_status" >&2
    exit 1
fi
out="${DAY2_OUTPUT_DIR:-$project_dir/results/day2_${task}_${mode_watts}w_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$out"
printf '%s\n' "$mode_status" > "$out/power_mode.txt"
sudo jetson_clocks --show > "$out/clocks_before.txt"
sha256sum "$bench" > "$out/binary_sha256.txt"
sha256sum "$model" > "$out/model_sha256.txt"
common=(-m "$model" -t 4 -b 512 -ub 128 -ctk f16 -ctv f16 -fa off)
monitor_pid=""
cleanup() {
    if [[ -n "$monitor_pid" ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
if [[ "$task" == power || "$task" == sustained ]]; then
    tegrastats --interval 500 --logfile "$out/tegrastats.log" 2> "$out/tegrastats_error.log" &
    monitor_pid=$!
    sleep 1
    if ! kill -0 "$monitor_pid" 2>/dev/null; then
        cat "$out/tegrastats_error.log" >&2; exit 1
    fi
fi
case "$task" in
    cpu_gpu)
        "$bench" "${common[@]}" -ngl 0 -dev none -p 128,512 -n 64 -d 0 -r 5 \
            -o json -oe md > "$out/q4_cpu.json" 2> "$out/q4_cpu.log"
        "$bench" "${common[@]}" -ngl 99 -dev CUDA0 -p 128,512 -n 64 -d 0 -r 5 \
            -o json -oe md > "$out/q4_gpu.json" 2> "$out/q4_gpu.log"
        ;;
    context)
        "$bench" "${common[@]}" -ngl 99 -dev CUDA0 -p 0 -n 64 -d 0,512,1024,2048 -r 5 \
            -v -o json -oe md > "$out/q4_depth.json" 2> "$out/q4_depth.log"
        ;;
    power)
        "$bench" "${common[@]}" -ngl 99 -dev CUDA0 -p 128,512 -n 64 -d 0 -r 5 \
            -o json -oe md > "$out/q4_bench.json" 2> "$out/q4_bench.log"
        ;;
    sustained)
        "$bench" "${common[@]}" -ngl 99 -dev CUDA0 -p 0 -n 64 -d 0 -r 160 \
            -o json -oe md > "$out/q4_sustained.json" 2> "$out/q4_sustained.log"
        ;;
esac
printf 'Results: %s\n' "$out"
