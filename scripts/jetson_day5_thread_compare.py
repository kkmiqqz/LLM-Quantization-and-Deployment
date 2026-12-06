"""Compare 4 versus 1 ORT CPU threads; graph optimization on, intra-op spinning off."""
import argparse
import datetime as dt
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
import time


def stop_process(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def snapshot(folder, suffix):
    commands = {
        "memory": ["free", "-h"],
        "vmstat": ["cat", "/proc/vmstat"],
        "clocks": ["sudo", "-n", "jetson_clocks", "--show"],
    }
    for name, command in commands.items():
        result = subprocess.run(command, capture_output=True, text=True)
        (folder / f"{name}_{suffix}.txt").write_text(result.stdout + result.stderr)


def number_file(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def auxiliary_sampler(folder, stop):
    gpu_files = []
    for device in sorted(Path("/sys/class/devfreq").glob("*")):
        try:
            name = (device / "name").read_text().strip()
        except OSError:
            name = ""
        if "gpu" in (device.name + " " + name).lower() and (device / "cur_freq").exists():
            gpu_files.append(device / "cur_freq")
    cooling = {}
    for device in Path("/sys/class/thermal").glob("cooling_device*"):
        try:
            name = (device / "type").read_text().strip()
        except OSError:
            continue
        if any(word in name for word in ("cpufreq", "devfreq", "throttle-alert", "hot-surface-alert")):
            cooling[f"{device.name}:{name}"] = device / "cur_state"
    (folder / "auxiliary_sources.json").write_text(json.dumps({
        "gpu_cur_freq_files": [str(path) for path in gpu_files],
        "cooling_files": {key: str(path) for key, path in cooling.items()},
        "interval_s": 0.5,
    }, indent=2))
    with (folder / "frequency_cooling.jsonl").open("w") as stream:
        while not stop.is_set():
            row = {
                "unix_s": time.time(),
                "gpu_frequency_hz": {str(path): number_file(path) for path in gpu_files},
                "cooling_states": {key: number_file(path) for key, path in cooling.items()},
            }
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            stop.wait(0.5)


def build_variants(base_path, folder):
    source = base_path.read_text()
    if "options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL" not in source:
        raise ValueError("The input benchmark must have graph optimization enabled")
    changes = [
        (
            "    options.intra_op_num_threads = args.threads",
            '    options.intra_op_num_threads = args.threads\n    options.add_session_config_entry("session.intra_op.allow_spinning", "0")',
        ),
        ('"threads": args.threads,', '"threads": args.threads, "intra_op_allow_spinning": "0",'),
        (
            '    print("实际 strict_mode：", actual_cuda.get("enable_skip_layer_norm_strict_mode"), flush=True)',
            '    print("实际 strict_mode：", actual_cuda.get("enable_skip_layer_norm_strict_mode"), flush=True)\n    print("实际 CPU线程数：", session.get_session_options().intra_op_num_threads, flush=True)\n    print("实际 intra-op spinning：", session.get_session_options().get_session_config_entry("session.intra_op.allow_spinning"), flush=True)',
        ),
        (
            '        start_ns = time.perf_counter_ns()',
            '        start_cpu_ns = time.process_time_ns()\n        start_ns = time.perf_counter_ns()',
        ),
        (
            '        end_ns = selected_ns',
            '        end_ns = selected_ns\n        process_cpu_ns = time.process_time_ns() - start_cpu_ns',
        ),
        (
            '            "generation_ms": total_ms, "decode_window_ms": decode_ms,',
            '            "generation_ms": total_ms, "decode_window_ms": decode_ms,\n            "process_cpu_seconds": process_cpu_ns / 1e9,\n            "process_cpu_core_equivalents": process_cpu_ns / (end_ns - start_ns),',
        ),
    ]
    for before, after in changes:
        if source.count(before) != 1:
            raise ValueError(f"Benchmark source differs at: {before}")
        source = source.replace(before, after, 1)
    paths = {}
    for count in ("4", "1"):
        path = folder / f"benchmark_threads_{count}.py"
        compile(source, str(path), "exec")
        path.write_text(source)
        paths[count] = path
    return paths


def read_monitor(path):
    rows = []
    tz = dt.timezone(dt.timedelta(hours=8))
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        stamp = dt.datetime.strptime(line[:19], "%m-%d-%Y %H:%M:%S").replace(tzinfo=tz).timestamp()
        cpu = re.search(r"\bCPU \[([^\]]+)\]", line)
        cpu_loads = [int(value) for value in re.findall(r"(\d+)%", cpu[1])] if cpu else []
        power = re.search(r"\bVDD_IN (\d+)mW/", line)
        sensors = {name: float(value) for name, value in re.findall(r"\b(\w+)@(-?\d+(?:\.\d+)?)C", line)}
        rows.append({
            "unix_s": stamp,
            "online_cpu_mean_utilization_pct": statistics.mean(cpu_loads) if cpu_loads else None,
            "vdd_in_w": int(power[1]) / 1000 if power else None,
            "cpu_temperature_c": sensors.get("cpu"), "gpu_temperature_c": sensors.get("gpu"),
        })
    return rows


def average(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return statistics.mean(values) if values else None


def fmt(value):
    return "NA" if value is None else f"{value:.2f}"


def summarize(folder, order, reference):
    monitor = read_monitor(folder / "tegrastats.log")
    auxiliary = [json.loads(line) for line in (folder / "frequency_cooling.jsonl").read_text().splitlines()]
    reference_tokens = json.loads((reference / "request_01.json").read_text())["generated_token_ids"]
    reference_prompt = json.loads((reference / "run_info.json").read_text())["prompt_token_ids"]
    cases = []
    for name, flag in order:
        case = folder / name
        info = json.loads((case / "run_info.json").read_text())
        if info["threads"] != int(flag) or info.get("intra_op_allow_spinning") != "0":
            raise ValueError(f"Unexpected thread settings in {name}")
        summary = json.loads((case / "summary.json").read_text())
        requests = [json.loads(path.read_text()) for path in sorted(case.glob("request_*.json"))]
        formal = [row for row in requests if not row["warmup"]]
        start = min(row["start_unix_s"] for row in formal)
        end = max(row["start_unix_s"] + row["generation_ms"] / 1000 for row in formal)
        # Tegrastats timestamps have one-second resolution; use enclosing second bins.
        selected = [row for row in monitor if math.floor(start) <= row["unix_s"] <= math.ceil(end)]
        aux = [row for row in auxiliary if start <= row["unix_s"] <= end]
        frequencies = sorted({value / 1e6 for row in aux for value in row["gpu_frequency_hz"].values() if value is not None})
        cooling_nonzero = sorted({key for row in aux for key, value in row["cooling_states"].items() if value is not None and value > 0 and "hot-surface-alert" not in key})
        result = {
            "case": name, "threads": info["threads"], "intra_op_allow_spinning": "0",
            "formal_requests": len(formal), "formal_start_unix_s": start, "formal_end_unix_s": end,
            "first_token_ms": summary["metrics"]["first_token_ms"],
            "generation_ms": summary["metrics"]["generation_ms"],
            "decode_tps": summary["metrics"]["decode_tps"],
            "matches_reference_tokens": info["prompt_token_ids"] == reference_prompt and all(row["generated_token_ids"] == reference_tokens for row in formal),
            "telemetry_samples": len(selected),
            "process_cpu_seconds_total": sum(row["process_cpu_seconds"] for row in formal),
            "process_cpu_core_equivalents": sum(row["process_cpu_seconds"] for row in formal) / (sum(row["generation_ms"] for row in formal) / 1000),
            "online_cpu_mean_utilization_pct": average(selected, "online_cpu_mean_utilization_pct"),
            "module_power_mean_w": average(selected, "vdd_in_w"),
            "cpu_temperature_peak_c": max((row["cpu_temperature_c"] for row in selected if row["cpu_temperature_c"] is not None), default=None),
            "gpu_temperature_peak_c": max((row["gpu_temperature_c"] for row in selected if row["gpu_temperature_c"] is not None), default=None),
            "observed_gpu_frequencies_mhz": frequencies,
            "observed_nonzero_cooling_states_except_surface_alert": cooling_nonzero,
        }
        cases.append(result)
    report = {
        "order": [name for name, _ in order], "reference_dir": str(reference), "cases": cases,
        "notes": {
            "cpu": "Mean utilization across online cores, then across monitor samples; system-wide, not process-only",
            "process_cpu": "Sum of process CPU time (all its threads) divided by sum of measured generation wall time; 1.0 means one fully busy logical CPU equivalent",
            "power": "Sample mean of left-hand VDD_IN readings in the approximate formal window; module input, not GPU-only",
            "alignment": "Tegrastats uses enclosing one-second bins; auxiliary sysfs samples use acquisition wall time",
            "cooling": "Only sampled cooling states are observed; missing frequency values are not replaced by zero",
        },
    }
    (folder / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nCPU线程数对照汇总（每组排除预热）：", flush=True)
    for row in cases:
        print(
            f"{row['case']}: 首token={row['first_token_ms']['mean']:.2f} ms | "
            f"整段={row['generation_ms']['mean']:.2f} ms | "
            f"Decode={row['decode_tps']['mean']:.2f} tok/s | "
            f"系统CPU均值={fmt(row['online_cpu_mean_utilization_pct'])}% | "
            f"进程CPU约={row['process_cpu_core_equivalents']:.2f}核 | "
            f"模块功率={fmt(row['module_power_mean_w'])} W | "
            f"输出与基线一致={row['matches_reference_tokens']}", flush=True,
        )
        print(
            f"  CPU/GPU峰温={fmt(row['cpu_temperature_peak_c'])}/{fmt(row['gpu_temperature_peak_c'])} °C | "
            f"GPU MHz={row['observed_gpu_frequencies_mhz']} | "
            f"采样到的非零限频设备状态={row['observed_nonzero_cooling_states_except_surface_alert']}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path.home() / "qwen-jetson"
    parser.add_argument("--bench-script", type=Path, default=base / "scripts/jetson_day5_ort_bench_graph_all.py")
    parser.add_argument("--reference-dir", type=Path, default=base / "results/day5_ort/graph_compare_20261203_163827/all")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.bench_script.is_file() or not (args.reference_dir / "request_01.json").is_file():
        raise FileNotFoundError("Missing graph-enabled benchmark or reference request")
    if subprocess.run(["pgrep", "-x", "llama-server"], stdout=subprocess.DEVNULL).returncode == 0:
        raise RuntimeError("Stop llama-server before this test")
    if args.output.exists():
        raise FileExistsError("Choose a new output directory; existing results will not be overwritten")
    args.output.mkdir(parents=True)
    mode = subprocess.run(["sudo", "-n", "nvpmodel", "-q"], capture_output=True, text=True, check=True)
    (args.output / "power_mode.txt").write_text(mode.stdout)
    if "NV Power Mode: 20W" not in mode.stdout:
        raise RuntimeError("This comparison requires the existing 20W mode")
    variants = build_variants(args.bench_script, args.output)
    order = [("threads4_1", "4"), ("threads1_1", "1"), ("threads1_2", "1"), ("threads4_2", "4")]
    snapshot(args.output, "before")
    stop = threading.Event()
    monitor = child = None
    worker = None
    print("结果目录：", args.output, flush=True)
    print("顺序：CPU线程4 → 1 → 1 → 4；均关闭忙等，每组预热1次、正式5次。", flush=True)
    with (args.output / "tegrastats_error.log").open("w") as errors:
        try:
            monitor = subprocess.Popen([
                "tegrastats", "--interval", "500", "--logfile", str(args.output / "tegrastats.log")
            ], stdout=subprocess.DEVNULL, stderr=errors)
            worker = threading.Thread(target=auxiliary_sampler, args=(args.output, stop), daemon=True)
            worker.start()
            time.sleep(1)
            if monitor.poll() is not None:
                raise RuntimeError("Tegrastats did not remain running")
            for name, flag in order:
                print(f"\n开始 {name}，CPU线程={flag}，intra-op spinning=0", flush=True)
                with (args.output / f"{name}.log").open("w") as log:
                    child = subprocess.Popen([
                        sys.executable, "-u", str(variants[flag]),
                        "--output", str(args.output / name), "--warmup", "1", "--repeats", "5",
                        "--threads", flag, "--max-new-tokens", "64",
                    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                    for line in child.stdout:
                        log.write(line)
                        log.flush()
                        print(line, end="", flush=True)
                    status = child.wait()
                    if status != 0:
                        raise RuntimeError(f"{name} failed with exit code {status}; results were retained")
                    child = None
        finally:
            stop_process(child)
            stop_process(monitor)
            stop.set()
            if worker is not None:
                worker.join(timeout=3)
            snapshot(args.output, "after")
    summarize(args.output, order, args.reference_dir)
    print("\n结果目录：", args.output, flush=True)


if __name__ == "__main__":
    main()
