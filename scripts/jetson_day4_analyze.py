"""Analyze the Day 4 service and ORT archive without a Jetson or model weights."""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import tarfile


SERVICE = "results/day4_service/sustained_20261202_144808/"
ORT = "results/day4_ort/"
TZ = dt.timezone(dt.timedelta(hours=8))


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def describe(values):
    values = list(values)
    return {
        "count": len(values), "mean": statistics.mean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else None,
        "median": statistics.median(values), "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99), "min": min(values), "max": max(values),
    }


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def close(a, b, label):
    if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError(f"Summary mismatch: {label}: {a} != {b}")


class Archive:
    def __init__(self, path):
        self.tar = tarfile.open(path, "r:gz")
        self.files = {m.name: m for m in self.tar.getmembers() if m.isfile()}

    def text(self, name):
        with self.tar.extractfile(self.files[name]) as stream:
            return stream.read().decode("utf-8")

    def json(self, name):
        return json.loads(self.text(name))


def parse_monitor(text, start_unix):
    patterns = {
        "ram_mb": r"\bRAM (\d+)/", "swap_mb": r"\bSWAP (\d+)/",
        "gpu_temperature_c": r"\bgpu@([\d.]+)C",
        "cpu_temperature_c": r"\bcpu@([\d.]+)C",
        "vdd_in_w": r"\bVDD_IN (\d+)mW/",
        "gpu_utilization_pct": r"\bGR3D_FREQ (\d+)%",
        "gpu_frequency_mhz": r"\bGR3D_FREQ \d+%@([\d.]+)",
        "emc_frequency_mhz": r"\bEMC_FREQ \d+%@([\d.]+)",
    }
    result = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        timestamp = dt.datetime.strptime(line[:19], "%m-%d-%Y %H:%M:%S").replace(tzinfo=TZ)
        row = {
            "sample": i, "timestamp": timestamp.isoformat(),
            "elapsed_s": timestamp.timestamp() - start_unix,
        }
        for key, pattern in patterns.items():
            match = re.search(pattern, line)
            row[key] = float(match[1]) if match else None
        if row["vdd_in_w"] is not None:
            row["vdd_in_w"] /= 1000
        cpu = re.search(r"\bCPU \[([^\]]+)\]", line)
        frequencies = re.findall(r"\d+%@([\d.]+)", cpu[1]) if cpu else []
        row["online_cpu_mean_frequency_mhz"] = (
            statistics.mean(map(float, frequencies)) if frequencies else None
        )
        result.append(row)
    return result


def metric_window(rows):
    good = [row for row in rows if row["ok"]]
    result = {"requests": len(rows), "successes": len(good), "failures": len(rows) - len(good)}
    result.update({key: describe(row[key] for row in good) for key in ("ttft_ms", "e2e_ms", "server_tps")})
    return result


def profile_counts(events):
    counts = collections.Counter()
    for event in events:
        args = event.get("args", {})
        if event.get("cat") == "Node" and args.get("provider") and args.get("op_name"):
            counts[(args["op_name"], args["provider"])] += 1
    return [{"op": op, "provider": ep, "count": n} for (op, ep), n in sorted(counts.items())]


def analyze(archive_path, output):
    source = Archive(archive_path)
    rows = [json.loads(line) for line in source.text(SERVICE + "requests.jsonl").splitlines()]
    if [row["index"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Missing or duplicated request index")
    checks = {"formal_requests": len(rows), "request_json_checked": 0, "sse_checked": 0}
    for row in rows:
        prefix = SERVICE + f"request_{row['index']:02d}"
        saved = source.json(prefix + ".json")
        if any(saved[key] != row[key] for key in saved):
            raise ValueError(f"Individual request differs from JSONL: {prefix}")
        checks["request_json_checked"] += 1
        content, first_ms, done = [], None, False
        for line in source.text(prefix + ".sse").splitlines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                continue
            event = json.loads(data)
            for choice in event.get("choices") or []:
                text = (choice.get("delta") or {}).get("content")
                if isinstance(text, str) and text:
                    content.append(text)
        for event in source.json(prefix + "_events.json"):
            if any((choice.get("delta") or {}).get("content") for choice in event["data"].get("choices") or []):
                first_ms = event["elapsed_ms"]
                break
        if not done or "".join(content) != row["text"]:
            raise ValueError(f"SSE content/termination mismatch: {prefix}")
        close(first_ms, row["ttft_ms"], prefix + " first content")
        checks["sse_checked"] += 1
    warmup = source.json(SERVICE + "request_00.json")
    checks["warmup_excluded"] = warmup["warmup"] and warmup["index"] == 0
    if not checks["warmup_excluded"]:
        raise ValueError("Warmup metadata is inconsistent")
    recorded = source.json(SERVICE + "summary.json")
    service = metric_window(rows)
    for key in ("requests", "successes", "failures"):
        if service[key] != recorded["overall"][key]:
            raise ValueError(f"Request count mismatch: {key}")
    for key in ("ttft_ms", "e2e_ms", "server_tps"):
        for stat in ("mean", "stdev"):
            close(service[key][stat], recorded["overall"][key][stat], key + stat)
    service.update({
        "actual_duration_s": recorded["actual_duration_s"],
        "stop_reason": recorded["stop_reason"],
        "prompt_token_counts": sorted({row["prompt_tokens"] for row in rows}),
        "completion_token_counts": sorted({row["completion_tokens"] for row in rows}),
        "cached_token_counts": sorted({row["cached_tokens"] for row in rows}),
        "unique_answers": len({row["text"] for row in rows}),
        "output_tokens_total": sum(row["completion_tokens"] for row in rows),
        "requests_per_second": len(rows) / recorded["actual_duration_s"],
        "server_prompt_ms": describe(row["timings"]["prompt_ms"] for row in rows),
        "server_predicted_ms": describe(row["timings"]["predicted_ms"] for row in rows),
    })
    run_info = source.json(SERVICE + "run_info.json")
    monitor = parse_monitor(source.text(SERVICE + "tegrastats.log"), run_info["start_unix_s"])
    monitored_keys = ("ram_mb", "swap_mb", "gpu_temperature_c", "cpu_temperature_c", "vdd_in_w", "gpu_utilization_pct")
    monitoring = {"samples": len(monitor), "window": "all recorded samples including preparation request"}
    for key in monitored_keys:
        values = [row[key] for row in monitor if row[key] is not None]
        monitoring[key] = {"start": values[0], "end": values[-1], **describe(values)}
    monitoring["gpu_frequency_recorded"] = any(row["gpu_frequency_mhz"] is not None for row in monitor)
    monitoring["emc_frequency_recorded"] = any(row["emc_frequency_mhz"] is not None for row in monitor)
    segments, segment_csv = [], []
    for i in range(4):
        subset = [row for row in rows if i * 300 <= row["elapsed_start_s"] < (i + 1) * 300]
        segment = {"start_min": i * 5, "end_min": (i + 1) * 5, **metric_window(subset)}
        for key in ("ttft_ms", "e2e_ms", "server_tps"):
            close(segment[key]["mean"], recorded["segments_5min"][i][key]["mean"], f"segment {i} {key}")
        samples = [row for row in monitor if i * 300 <= row["elapsed_s"] < (i + 1) * 300]
        segment["monitor_samples"] = len(samples)
        segment["monitor_mean"] = {key: statistics.mean(row[key] for row in samples) for key in monitored_keys}
        segments.append(segment)
        flat = {key: segment[key] for key in ("start_min", "end_min", "requests", "successes", "failures")}
        for key in ("ttft_ms", "e2e_ms", "server_tps"):
            for stat in ("mean", "stdev", "p95"):
                flat[f"{key}_{stat}"] = segment[key][stat]
        flat.update({f"monitor_{key}_mean": value for key, value in segment["monitor_mean"].items()})
        segment_csv.append(flat)
    service["segments_5min"] = segments
    service["last_vs_first_pct"] = {
        key: (segments[-1][key]["mean"] / segments[0][key]["mean"] - 1) * 100
        for key in ("ttft_ms", "e2e_ms", "server_tps")
    }
    vmstats = [{key: int(value) for key, value in (line.split() for line in source.text(SERVICE + name).splitlines())} for name in ("vmstat_before.txt", "vmstat_after.txt")]
    rss = [int(source.text(SERVICE + name).splitlines()[1].split()[1]) for name in ("server_process_before.txt", "server_process_after.txt")]
    monitoring["server_rss_mib"] = {"before": rss[0] / 1024, "after": rss[1] / 1024, "delta": (rss[1] - rss[0]) / 1024}
    monitoring["system_counter_delta"] = {key: vmstats[1][key] - vmstats[0][key] for key in ("pswpin", "pswpout", "pgmajfault", "oom_kill")}
    forward = source.json(ORT + "forward_20261203_140704/summary.json")
    profile = profile_counts(source.json(ORT + "forward_20261203_140704/ort_profile_2026-12-03_14-07-04.json"))
    if profile != forward["operator_execution"]:
        raise ValueError("Profile event counts differ from saved summary")
    cases = [
        ("before_strict", "quantization", "generate_20261203_141600/generation.json"),
        ("before_strict", "math", "check_math_20261203_143534/generation.json"),
        ("strict_1", "math", "strict_20261203_144500/math/generation.json"),
        ("strict_1", "quantization", "strict_20261203_144500/quantization/generation.json"),
    ]
    ort_rows, ort_steps = [], []
    for stage, task, name in cases:
        data = source.json(ORT + name)
        tokens = data["generated_token_ids"]
        if len(tokens) != data["generated_tokens_including_eos"] or len(tokens) != len(data["steps"]):
            raise ValueError("Generation token/step count differs")
        for step in data["steps"]:
            if step["kv_length"] != data["prompt_tokens"] + step["index"] - 1:
                raise ValueError("Unexpected KV length")
            ort_steps.append({"stage": stage, "task": task, **step})
        ort_rows.append({
            "stage": stage, "task": task, "question": data["question"],
            "prompt_tokens": data["prompt_tokens"], "output_tokens_including_eos": len(tokens),
            "answer": data["answer"], "echoed_question": data["answer"] == data["question"],
            "finish_reason": data["finish_reason"], "load_seconds": data["load_seconds"],
            "generation_loop_seconds": data["generation_loop_seconds"],
            "first_step_ms": data["steps"][0]["step_ms"],
            "source": ORT + name,
        })
    comparison = source.json(ORT + "compare_kv_20261203_144028/comparison.json")
    match = sum(row["same_top1"] for row in comparison["records"])
    if match != comparison["matching_steps"]:
        raise ValueError("KV comparison count mismatch")
    for task in ("math", "quantization"):
        log = source.text(ORT + f"strict_20261203_144500/{task}.log")
        if "实际 strict_mode： 1" not in log:
            raise ValueError("Strict mode was not confirmed in the saved log")
    summary = {
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "service": service, "monitoring": monitoring,
        "ort": {
            "version": forward["ort_version"], "cuda_matmul_smoke_passed": "PASS" in source.text(ORT + "cuda_smoke.log"),
            "forward_profile_stage": "before_strict_fix", "forward_runs": forward["runs"],
            "operator_execution": profile, "generation_cases": ort_rows,
            "kv_comparison_stage": "before_strict_fix", "kv_top1_matches": match,
            "kv_comparison_steps": len(comparison["records"]),
            "kv_max_logit_abs_diff": max(row["max_abs_diff"] for row in comparison["records"]),
            "latest_status": "ORT CUDA text generation smoke tests passed with strict_mode=1; GenAI wrapper not verified",
        },
        "checks": checks,
        "methods": {
            "percentile": "linear interpolation at (n-1)*q; empirical sample quantile",
            "monitor_alignment": "second-resolution Asia/Shanghai timestamps minus run_info.start_unix_s; approximate segment boundaries",
            "power": "sample mean of left-hand VDD_IN instantaneous readings; entire monitoring window",
            "rss": "process RSS KiB converted to MiB; before preparation request versus after formal requests",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    samples = [{
        key: row[key] for key in ("index", "ok", "elapsed_start_s", "elapsed_end_s", "ttft_ms", "e2e_ms", "server_tps", "prompt_tokens", "completion_tokens", "cached_tokens", "finish_reason")
    } for row in rows]
    write_csv(output / "request_samples.csv", samples)
    write_csv(output / "service_windows.csv", segment_csv)
    write_csv(output / "telemetry.csv", monitor)
    write_csv(output / "ort_generation.csv", ort_rows)
    write_csv(output / "ort_steps.csv", ort_steps)
    write_csv(output / "ort_operator_execution.csv", profile)
    write_csv(output / "kv_comparison.csv", comparison["records"])
    source.tar.close()
    return summary, samples, monitor


def plots(output, summary, requests, telemetry):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#2563eb", "#0f766e", "#9333ea"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.3), sharex=True, constrained_layout=True)
    for ax, key, label, color in zip(axes, ("ttft_ms", "e2e_ms", "server_tps"), ("First content latency (ms)", "Complete response (ms)", "Server decode (token/s)"), colors):
        ax.scatter([row["elapsed_start_s"] / 60 for row in requests], [row[key] for row in requests], s=7, alpha=0.35, color=color)
        for segment in summary["service"]["segments_5min"]:
            ax.hlines(segment[key]["mean"], segment["start_min"], segment["end_min"], color="#111827", linewidth=2.2)
        ax.set_ylabel(label)
        ax.grid(alpha=0.18)
        ax.set_xlim(0, 20.1)
    axes[0].set_title("Q4 service: 599 sequential requests over 20 minutes\nDots: requests; black lines: five-minute means", loc="left", fontsize=12)
    axes[-1].set_xlabel("Elapsed time (min)")
    fig.savefig(output / "service_sustained.png", dpi=180)
    plt.close(fig)

    rows = [row for row in telemetry if 0 <= row["elapsed_s"] <= summary["service"]["actual_duration_s"]]
    times = [row["elapsed_s"] / 60 for row in rows]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.3), sharex=True, constrained_layout=True)
    for key, label, color in (("gpu_temperature_c", "GPU", "#d97706"), ("cpu_temperature_c", "CPU", "#dc2626")):
        axes[0].plot(times, [row[key] for row in rows], label=label, color=color, linewidth=1)
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].legend(ncol=2, loc="lower right")
    axes[0].set_title("Q4 service telemetry during the formal request window", loc="left", fontsize=12)
    axes[1].plot(times, [row["vdd_in_w"] for row in rows], color="#0f766e", linewidth=0.8)
    axes[1].set_ylabel("Module VDD_IN (W)")
    axes[2].plot(times, [row["ram_mb"] for row in rows], color="#2563eb", linewidth=0.9)
    axes[2].set_ylabel("System RAM (reported MB)")
    axes[2].set_ylim(4495, 4540)
    axes[2].text(0.98, 0.09, "SWAP = 0 throughout the full monitoring window", transform=axes[2].transAxes, ha="right", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.18)
        ax.set_xlim(0, 20.1)
    axes[-1].set_xlabel("Elapsed time (min)")
    fig.savefig(output / "service_telemetry.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "results/jetson_day4_20261203"
    parser.add_argument("--raw-archive", type=Path, default=default / "raw_results.tar.gz")
    parser.add_argument("--output", type=Path, default=default)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    summary, requests, telemetry = analyze(args.raw_archive, args.output)
    if args.plots:
        plots(args.output, summary, requests, telemetry)
    print(json.dumps({
        "requests": summary["service"]["requests"], "monitor_samples": summary["monitoring"]["samples"],
        "ttft_ms": summary["service"]["ttft_ms"]["mean"], "e2e_ms": summary["service"]["e2e_ms"]["mean"],
        "vdd_in_w": summary["monitoring"]["vdd_in_w"]["mean"], "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
