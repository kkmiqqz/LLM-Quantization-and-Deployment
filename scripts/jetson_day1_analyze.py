#!/usr/bin/env python3
"""Validate and summarize matched llama-bench runs; optionally render figures."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path

MODELS = ("f16", "q8", "q4")
LABELS = {"f16": "FP16", "q8": "Q8_0", "q4": "Q4_K_M"}
TESTS = ((128, 0), (512, 0), (0, 64))
EXPECTED = {"n_batch": 512, "n_ubatch": 128, "n_threads": 4,
            "type_k": "f16", "type_v": "f16", "n_gpu_layers": 99,
            "flash_attn": 0, "n_depth": 0}


def csv_write(path, rows):
    if not rows:
        raise ValueError(f"No records for {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_bench(directory, platform, source_root, archive_name):
    summary, samples = [], []
    for model in MODELS:
        path = directory / f"{model}_bench.json"
        data = json.loads(path.read_text())
        if len(data) != 3 or {(r["n_prompt"], r["n_gen"]) for r in data} != set(TESTS):
            raise ValueError(f"Unexpected test matrix: {path}")
        load_log = (directory / f"{model}_bench.log").read_text(errors="replace")
        offload = re.search(r"offloaded (\d+)/(\d+) layers to GPU", load_log)
        if not offload or offload.group(1) != offload.group(2):
            raise ValueError(f"Cannot verify complete GPU offload: {path}")
        for row in data:
            for key, value in EXPECTED.items():
                if row.get(key) != value:
                    raise ValueError(f"{path}: {key}={row.get(key)!r}; expected {value!r}")
            values = row["samples_ts"]
            if len(values) != 5 or len(row["samples_ns"]) != 5:
                raise ValueError(f"Expected five repetitions: {path}")
            if not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError(f"Invalid throughput sample: {path}")
            # Printed per-repetition t/s values are rounded in llama-bench JSON.
            if not math.isclose(statistics.mean(values), row["avg_ts"], rel_tol=2e-5, abs_tol=.02):
                raise ValueError(f"Mean does not agree with samples: {path}")
            if not math.isclose(statistics.stdev(values), row["stddev_ts"], rel_tol=.003, abs_tol=.03):
                raise ValueError(f"Standard deviation does not agree with samples: {path}")
            test = f"PP{row['n_prompt']}" if row["n_prompt"] else f"TG{row['n_gen']}"
            source_file = archive_name + "::" + path.relative_to(source_root).as_posix()
            record = dict(platform=platform, model=LABELS[model], test=test,
                          mean_tokens_s=row["avg_ts"], std_tokens_s=row["stddev_ts"],
                          cv_percent=100 * row["stddev_ts"] / row["avg_ts"],
                          repetitions=5, model_tensor_bytes=row["model_size"],
                          requested_gpu_layers=row["n_gpu_layers"],
                          actual_gpu_layers=int(offload.group(1)),
                          reported_build_commit=row["build_commit"],
                          source_file=source_file)
            summary.append(record)
            for index, value in enumerate(values, 1):
                samples.append(dict(platform=platform, model=LABELS[model], test=test,
                                    repetition=index, tokens_s=value,
                                    duration_ns=row["samples_ns"][index - 1]))
    return summary, samples


def telemetry(directory):
    all_samples, overview = [], []
    patterns = {"ram_mb": r"\bRAM (\d+)/", "swap_mb": r"\bSWAP (\d+)/",
                "module_input_mw": r"\bVDD_IN (\d+)mW/",
                "gpu_temp_c": r"\bgpu@([\d.]+)C", "cpu_temp_c": r"\bcpu@([\d.]+)C"}
    for model in MODELS:
        path = directory / f"{model}_tegrastats.log"
        records = []
        for index, line in enumerate(path.read_text().splitlines()):
            # The device timestamps have one-second precision, while sampling is 500 ms.
            timestamp = datetime.strptime(line[:19], "%m-%d-%Y %H:%M:%S")
            record = dict(model=LABELS[model], sample=index,
                          logged_time_asia_shanghai=timestamp.isoformat(),
                          elapsed_s_approx=index * .5)
            for key, pattern in patterns.items():
                match = re.search(pattern, line)
                if not match:
                    raise ValueError(f"Missing {key}: {path}:{index + 1}")
                record[key] = float(match.group(1))
            records.append(record)
        if not records:
            raise ValueError(f"Empty telemetry: {path}")
        all_samples.extend(records)
        overview.append(dict(
            model=LABELS[model], samples=len(records), sample_interval_ms=500,
            approximate_span_s=(len(records) - 1) * .5,
            system_ram_peak_mb=max(r["ram_mb"] for r in records),
            system_swap_first_mb=records[0]["swap_mb"],
            system_swap_peak_mb=max(r["swap_mb"] for r in records),
            system_swap_last_mb=records[-1]["swap_mb"],
            module_input_mean_w=statistics.mean(r["module_input_mw"] for r in records) / 1000,
            module_input_peak_w=max(r["module_input_mw"] for r in records) / 1000,
            gpu_temp_first_c=records[0]["gpu_temp_c"],
            gpu_temp_peak_c=max(r["gpu_temp_c"] for r in records),
            cpu_temp_peak_c=max(r["cpu_temp_c"] for r in records),
            window="entire run: baseline/loading/warmup/PP/TG/teardown; not decode-only",
        ))
    return all_samples, overview


def gains(summary):
    lookup = {(r["platform"], r["model"], r["test"]): r for r in summary}
    rows = []
    for platform in ("jetson_orin_nx8gb", "rtx3090"):
        for test in ("PP128", "PP512", "TG64"):
            base = lookup[platform, "FP16", test]["mean_tokens_s"]
            for model in ("Q8_0", "Q4_K_M"):
                rows.append(dict(platform=platform, model=model, test=test,
                                 throughput_ratio_to_fp16=lookup[platform, model, test]["mean_tokens_s"] / base))
    return rows


def figures(summary, samples, monitoring, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    colors = {"FP16": "#64748b", "Q8_0": "#0d9488", "Q4_K_M": "#2563eb"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.facecolor": "white"})
    lookup = {(r["platform"], r["model"], r["test"]): r for r in summary}
    names = list(colors)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    for row, (platform, title) in enumerate((("jetson_orin_nx8gb", "Jetson Orin NX 8GB / 15W"), ("rtx3090", "RTX 3090"))):
        for col, test in enumerate(("PP128", "PP512", "TG64")):
            ax = axes[row, col]
            data = [lookup[platform, m, test] for m in names]
            bars = ax.bar(names, [d["mean_tokens_s"] for d in data],
                          yerr=[d["std_tokens_s"] for d in data], capsize=4,
                          color=[colors[m] for m in names], width=.62)
            ax.set_title(f"{title}\n{test}", fontsize=11)
            ax.set_ylabel("Tokens / second")
            ax.grid(axis="y", alpha=.18)
            ax.set_axisbelow(True)
            ax.set_ylim(0, max(d["mean_tokens_s"] + d["std_tokens_s"] for d in data) * 1.26)
            for bar, d in zip(bars, data):
                ax.text(bar.get_x() + bar.get_width()/2, d["mean_tokens_s"] + d["std_tokens_s"],
                        f"{d['mean_tokens_s']:,.2f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("Matched llama.cpp benchmark: mean +/- sample SD (n=5)", fontsize=15)
    fig.text(.5, .015, "Independent PP/TG tests | threads=4 | batch=512 | ubatch=128 | KV=FP16 | Flash Attention off\nEach panel has its own y-axis scale. All repetitions retained.", ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .07, 1, .94))
    fig.savefig(out / "throughput_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, (platform, title) in zip(axes, (("jetson_orin_nx8gb", "Jetson Orin NX 8GB / 15W"), ("rtx3090", "RTX 3090"))):
        for offset, model in ((-.17, "Q8_0"), (.17, "Q4_K_M")):
            ratios = [lookup[platform, model, t]["mean_tokens_s"] / lookup[platform, "FP16", t]["mean_tokens_s"] for t in ("PP128", "PP512", "TG64")]
            bars = ax.bar([i + offset for i in range(3)], ratios, .30, color=colors[model], label=model)
            ax.bar_label(bars, labels=[f"{v:.2f}x" for v in ratios], padding=4)
        ax.axhline(1, color="#64748b", linestyle="--", linewidth=1)
        ax.set_xticks(range(3), ("PP128", "PP512", "TG64"))
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, 2.4)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Throughput ratio to FP16")
    axes[1].legend(frameon=False, loc="upper left")
    fig.suptitle("Quantization benefit depends on inference stage", fontsize=15)
    fig.text(.5, .015, "Ratios of measured means; not confidence intervals. FP16 baseline = 1.0.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, .92))
    fig.savefig(out / "quantization_gain.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.4), sharex=True)
    for model in names:
        rows = [r for r in monitoring if r["model"] == model]
        x = [r["elapsed_s_approx"] for r in rows]
        for ax, key, scale in zip(axes, ("ram_mb", "module_input_mw", "gpu_temp_c"), (1, .001, 1)):
            ax.plot(x, [r[key] * scale for r in rows], label=model, color=colors[model], linewidth=1.7)
    for ax, label in zip(axes, ("System RAM (reported MB)", "Module input VDD_IN (W)", "GPU temperature (C)")):
        ax.set_ylabel(label)
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False, ncol=3)
    axes[-1].set_xlabel("Approximate seconds since each model's monitoring began")
    fig.suptitle("Jetson monitoring: complete benchmark windows", fontsize=15)
    fig.text(.5, .015, "Separate sequential runs; different initial temperatures. Includes loading, warmup, PP, TG and teardown.\nRAM is system-wide; power is module input, not wall power or decode-only power. No thermal-stability claim.", ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .07, 1, .95))
    fig.savefig(out / "jetson_monitoring.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    for ax, test in zip(axes, ("PP128", "PP512", "TG64")):
        for model in names:
            row = [r for r in samples if r["platform"] == "rtx3090" and r["model"] == model and r["test"] == test]
            mean = lookup["rtx3090", model, test]["mean_tokens_s"]
            ax.plot([r["repetition"] for r in row], [r["tokens_s"] / mean for r in row], marker="o", color=colors[model], label=model)
        ax.axhline(1, color="#64748b", linestyle="--", linewidth=1)
        ax.set_title(test)
        ax.set_xlabel("Measured repetition")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Throughput / five-run mean")
    axes[2].legend(frameon=False)
    fig.suptitle("RTX 3090: early-prefill variation remains visible", fontsize=15)
    fig.text(.5, .015, "All five repetitions retained. A slower first sample is observed; its cause is not established.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .91))
    fig.savefig(out / "repetition_variability.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plots", action="store_true", help="Requires matplotlib")
    args = parser.parse_args()
    source_archive = args.raw_archive.resolve()
    summary, samples, provenance = [], [], []
    with tempfile.TemporaryDirectory(prefix="qwen-day1-analysis-") as temp:
        raw_root = Path(temp)
        with tarfile.open(source_archive, "r:gz") as archive:
            for member in archive.getmembers():
                relative = Path(member.name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Unsafe archive member")
                if not member.isfile():
                    continue
                destination = raw_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.extractfile(member).read())
        directories = {}
        for platform, folder in (("jetson_orin_nx8gb", "jetson"), ("rtx3090", "rtx3090")):
            candidates = list((raw_root / folder).glob("*/q4_bench.json"))
            if len(candidates) != 1:
                raise ValueError(f"Expected one run for {platform}")
            directory = candidates[0].parent
            directories[platform] = directory
            rows, repetitions = load_bench(directory, platform, raw_root, source_archive.name)
            summary.extend(rows)
            samples.extend(repetitions)
            environment = (directory / "environment.txt").read_text()
            if "f477f795cb071baf5b8af6488378366a72034ac4" not in environment:
                raise ValueError(f"Missing expected source revision: {platform}")
            for path in sorted(directory.iterdir()):
                if path.is_file():
                    provenance.append(dict(
                        platform=platform,
                        path=source_archive.name + "::" + path.relative_to(raw_root).as_posix(),
                        bytes=path.stat().st_size,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for model in LABELS.values():
            sizes = {r["model_tensor_bytes"] for r in summary if r["model"] == model}
            if len(sizes) != 1:
                raise ValueError(f"Model tensor byte counts differ: {model}")
        monitoring, overview = telemetry(directories["jetson_orin_nx8gb"])
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    csv_write(out / "benchmark_summary.csv", summary)
    csv_write(out / "repetition_samples.csv", samples)
    csv_write(out / "quantization_gains.csv", gains(summary))
    csv_write(out / "jetson_telemetry_samples.csv", monitoring)
    csv_write(out / "jetson_telemetry_summary.csv", overview)
    report = dict(
        status="passed", benchmark_rows=len(summary), repetitions=len(samples),
        telemetry_samples=len(monitoring), expected_parameters=EXPECTED,
        source_revision="f477f795cb071baf5b8af6488378366a72034ac4",
        raw_archive=source_archive.name,
        raw_archive_sha256=hashlib.sha256(source_archive.read_bytes()).hexdigest(),
        limitations=[
            "Jetson binary reports unknown build: source revision is retained in environment.txt.",
            "GGUF checksums were not included; equal tensor sizes do not prove byte identity.",
            "Telemetry covers complete mixed-phase runs; no stage-specific energy, J/token or process-only RAM estimate.",
            "Five repetitions within one benchmark process, not independent process launches."],
        raw_files=provenance)
    (out / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if args.plots:
        figures(summary, samples, monitoring, out)
    print(f"Validated {len(summary)} groups / {len(samples)} repetitions / {len(monitoring)} telemetry samples.")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
