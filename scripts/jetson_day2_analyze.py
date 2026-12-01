#!/usr/bin/env python3
"""Rebuild Day 2 CSVs and figures from the supplied archive; no device access.

Analysis uses only the Python standard library. --plots additionally needs
matplotlib. Original files are copied verbatim into output/raw/.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import statistics as st
import tarfile
from datetime import datetime
from pathlib import Path, PurePosixPath


COMMON = ("model_type", "model_size", "model_n_params", "n_batch", "n_ubatch",
          "n_threads", "type_k", "type_v", "flash_attn")
PALETTE = {"cpu": "#728395", "gpu": "#168E90", "10W": "#168E90",
           "15W": "#477BC2", "20W": "#D87B33"}


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def first_number(pattern, text, cast=float):
    match = re.search(pattern, text)
    return cast(match[1]) if match else None


def telemetry(text, run_id, raw_path):
    result = []
    start = None
    for line in text.splitlines():
        if not re.search(r"\bRAM\s+\d+/", line):
            continue
        stamp = datetime.strptime(line[:19], "%m-%d-%Y %H:%M:%S")
        start = start or stamp
        row = dict(run_id=run_id, sample_index=len(result) + 1,
                   local_timestamp=stamp.isoformat(),
                   elapsed_wall_s=(stamp-start).total_seconds(), source=raw_path)
        for name in ("RAM", "SWAP"):
            row[f"{name.lower()}_mb"] = first_number(
                rf"\b{name}\s+(\d+)/", line, int)
        for sensor in ("gpu", "cpu"):
            row[f"{sensor}_temp_c"] = first_number(
                rf"\b{sensor}@(-?\d+(?:\.\d+)?)C", line)
        row["gpu_util_pct"] = first_number(r"\bGR3D_FREQ\s+(\d+)%", line)
        freq = re.search(r"\bGR3D_FREQ\s+(?:\d+%\s*)?@(\[[^]]+\]|\d+)", line)
        row["gpu_freq_mhz"] = (st.mean(float(x) for x in re.findall(r"\d+", freq[1]))
                               if freq else None)
        row["emc_freq_mhz"] = first_number(r"\bEMC_FREQ\s+(?:\d+%\s*)?@(\d+)", line)
        # Preserve actual rail names. Never relabel the combined rail as GPU-only.
        for rail, current, average in re.findall(
                r"\b(VDD_[A-Z0-9_]+)\s+(\d+(?:\.\d+)?)(?:mW)?/(\d+(?:\.\d+)?)(?:mW)?", line):
            row[f"{rail}_current_w"] = float(current)/1000
            row[f"{rail}_reported_average_w"] = float(average)/1000
        result.append(row)
    if not result:
        raise ValueError(f"No telemetry samples in {raw_path}")
    return result


def summarize_telemetry(rows, run_id):
    summary = dict(run_id=run_id, sample_count=len(rows),
                   observed_wall_span_s=rows[-1]["elapsed_wall_s"],
                   nominal_interval_ms=500,
                   timestamp_resolution_s=1,
                   power_scope="whole_process_window_including_startup_warmup_and_exit")
    for key in ("ram_mb", "swap_mb", "gpu_temp_c", "cpu_temp_c", "gpu_util_pct",
                "gpu_freq_mhz", "emc_freq_mhz"):
        values = [r[key] for r in rows if r.get(key) is not None]
        summary[f"{key}_valid_samples"] = len(values)
        for suffix, val in (("start", values[0] if values else None),
                            ("end", values[-1] if values else None),
                            ("mean", st.mean(values) if values else None),
                            ("peak", max(values) if values else None)):
            summary[f"{key}_{suffix}"] = val
    rails = sorted({k for r in rows for k in r if k.endswith("_current_w")})
    for key in rails:
        values = [r[key] for r in rows if r.get(key) is not None]
        summary[key.replace("_current_w", "_mean_w")] = st.mean(values)
        summary[key.replace("_current_w", "_peak_w")] = max(values)
    return summary


def parse_clock(text, run_id, source):
    return dict(run_id=run_id,
                online_cpus=(re.search(r"Online CPUs:\s*([^\n]+)", text)[1]),
                cpu_max_mhz=first_number(r"cpu0:.*?MaxFreq=(\d+)", text)/1000,
                gpu_max_mhz=first_number(r"GPU MinFreq=\d+ MaxFreq=(\d+)", text)/1e6,
                active_gpu_tpcs=first_number(r"Active GPU TPCs:\s*(\d+)", text, int),
                emc_max_mhz=first_number(r"EMC MinFreq=\d+ MaxFreq=(\d+)", text)/1e6,
                emc_freq_override=first_number(r"FreqOverride=(\d+)", text, int),
                source=source)


def analyze(archive, output):
    output.mkdir(parents=True, exist_ok=True)
    archive_bytes = archive.read_bytes()
    source_hash = hashlib.sha256(archive_bytes).hexdigest()
    files = {}
    with tarfile.open(archive) as tf:
        for member in tf.getmembers():
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or member.issym() or member.islnk():
                raise ValueError(f"Unsafe archive member: {member.name}")
            if member.isfile():
                if member.name in files:
                    raise ValueError(f"Duplicate archive member: {member.name}")
                files[member.name] = tf.extractfile(member).read()
    for name, data in files.items():
        target = output / "raw" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    raw_archive = output / "raw_results.tar.gz"
    if raw_archive.resolve() != archive.resolve():
        shutil.copyfile(archive, raw_archive)

    benchmark, repetitions, parsed = [], [], {}
    for name, payload in files.items():
        if not name.endswith(".json"):
            continue
        filename = PurePosixPath(name).name
        if filename == "q4_cpu.json":
            run_id = "cpu"
        elif filename == "q4_gpu.json":
            run_id = "gpu"
        elif filename == "q4_depth.json":
            run_id = "context"
        elif filename in ("q4_bench.json", "q4_sustained.json"):
            mode = files[str(PurePosixPath(name).parent / "power_mode.txt")].decode()
            watts = re.search(r"NV Power Mode:\s*(\d+)W", mode)[1]
            run_id = ("sustained" if filename == "q4_sustained.json" else "power") + watts
        else:
            raise ValueError(f"Unrecognized JSON: {name}")
        if run_id in parsed:
            raise ValueError(f"Multiple runs for {run_id}; supply one explicitly selected run per group")
        data = json.loads(payload)
        parsed[run_id] = (name, data)
        for row in data:
            test = f"pp{row['n_prompt']}" if row["n_prompt"] else f"tg{row['n_gen']}"
            samples = row["samples_ns"]
            tokens = row["n_prompt"] + row["n_gen"]
            exact_ts = [tokens * 1e9 / ns for ns in samples]
            if len(samples) != len(row["samples_ts"]) or len(samples) < 2:
                raise ValueError(f"Invalid samples: {name}/{test}")
            if not math.isclose(st.mean(exact_ts), row["avg_ts"], abs_tol=1e-5):
                raise ValueError(f"Mean mismatch: {name}/{test}")
            if not math.isclose(st.stdev(exact_ts), row["stddev_ts"], abs_tol=1e-5):
                raise ValueError(f"SD mismatch: {name}/{test}")
            item = dict(run_id=run_id, test=test, history_tokens=row["n_depth"],
                        repeats=len(samples), mean_tps=row["avg_ts"], sd_tps=row["stddev_ts"],
                        cv_pct=100*row["stddev_ts"]/row["avg_ts"],
                        measured_duration_s=sum(samples)/1e9,
                        test_time_utc=row["test_time"], source="raw/" + name,
                        **{k: row[k] for k in COMMON}, devices=row["devices"],
                        n_gpu_layers=row["n_gpu_layers"], build_commit=row["build_commit"],
                        build_number=row["build_number"])
            benchmark.append(item)
            for i, (ns, reported, exact) in enumerate(zip(samples, row["samples_ts"], exact_ts), 1):
                repetitions.append(dict(run_id=run_id, test=test, history_tokens=row["n_depth"],
                                        repetition=i, duration_ns=ns, reported_tps=reported,
                                        tps_from_duration=exact, source="raw/"+name))

    required = {"cpu", "gpu", "context", "power10", "power15", "power20", "sustained20"}
    if set(parsed) != required:
        raise ValueError(f"Expected groups {required}; found {set(parsed)}")
    first = benchmark[0]
    for item in benchmark:
        for key in COMMON:
            if item[key] != first[key]:
                raise ValueError(f"Common control differs: {key}")
    for rid in ("cpu", "gpu", "power10", "power15", "power20"):
        rows = [r for r in benchmark if r["run_id"] == rid]
        if {r["test"] for r in rows} != {"pp128", "pp512", "tg64"}:
            raise ValueError(f"Missing tests in {rid}")
    if [r["repeats"] for r in benchmark if r["run_id"] == "sustained20"] != [160]:
        raise ValueError("Sustained run is not 160 repetitions")

    source, data = parsed["context"]
    context_log = files[str(PurePosixPath(source).parent / "q4_depth.log")].decode()
    allocations = re.findall(
        r"llama_kv_cache: size =\s*([0-9.]+) MiB\s*\(\s*(\d+) cells", context_log)
    if len(allocations) != len(data):
        raise ValueError("KV allocation count mismatch")
    context = []
    for row, (mib, cells) in zip(data, allocations):
        size, capacity = float(mib), int(cells)
        if capacity < row["n_depth"]+row["n_gen"]:
            raise ValueError("Insufficient KV capacity")
        context.append(dict(history_tokens=row["n_depth"], output_tokens=row["n_gen"],
                            allocated_cells=capacity, allocated_kv_mib=size,
                            kib_per_cell=size*1024/capacity,
                            mean_tps=row["avg_ts"], sd_tps=row["stddev_ts"],
                            throughput_drop_pct=100*(1-row["avg_ts"]/data[0]["avg_ts"]),
                            ms_per_token=1000/row["avg_ts"],
                            source="raw/"+source))
    architecture = {}
    for key in ("n_layer", "n_head_kv", "n_embd_head_k", "n_embd_head_v"):
        architecture[key] = first_number(rf"print_info: {key}\s*=\s*(\d+)", context_log, int)
    bytes_per_cell = (architecture["n_layer"] * architecture["n_head_kv"] *
                      (architecture["n_embd_head_k"]+architecture["n_embd_head_v"]) * 2)
    if any(not math.isclose(r["kib_per_cell"]*1024, bytes_per_cell) for r in context):
        raise ValueError("KV formula does not match allocation logs")

    telemetry_rows, telemetry_summaries, clocks = [], [], []
    for run_id in ("power10", "power15", "power20", "sustained20"):
        source, _ = parsed[run_id]
        parent = PurePosixPath(source).parent
        path = str(parent / "tegrastats.log")
        rows = telemetry(files[path].decode(), run_id, "raw/"+path)
        telemetry_rows.extend(rows)
        telemetry_summaries.append(summarize_telemetry(rows, run_id))
        clock = str(parent / "clocks_before.txt")
        clocks.append(parse_clock(files[clock].decode(), run_id, "raw/"+clock))
        errors = files[str(parent / "tegrastats_error.log")]
        if errors.strip():
            raise ValueError(f"Telemetry error log is not empty: {parent}")

    source, data = parsed["sustained20"]
    sustained_row = data[0]
    durations = sustained_row["samples_ns"]
    # Use exact inverse-duration rates, not the rounded display samples.
    rates = [64*1e9/ns for ns in durations]
    segments = []
    for i in range(4):
        a, b = i*40, (i+1)*40
        part = rates[a:b]
        segments.append(dict(segment=i+1, first_repetition=a+1, last_repetition=b,
                             mean_tps=st.mean(part), sd_tps=st.stdev(part),
                             min_tps=min(part), max_tps=max(part),
                             measured_duration_s=sum(durations[a:b])/1e9))
    speedups = []
    for test in ("pp128", "pp512", "tg64"):
        cpu = next(r for r in benchmark if r["run_id"] == "cpu" and r["test"] == test)
        gpu = next(r for r in benchmark if r["run_id"] == "gpu" and r["test"] == test)
        speedups.append(dict(test=test, cpu_tps=cpu["mean_tps"], gpu_tps=gpu["mean_tps"],
                             gpu_over_cpu=gpu["mean_tps"]/cpu["mean_tps"]))
    for name, values in (("benchmark_summary.csv", benchmark),
                         ("repetition_samples.csv", repetitions),
                         ("cpu_gpu_speedup.csv", speedups),
                         ("context_kv_summary.csv", context),
                         ("telemetry_samples.csv", telemetry_rows),
                         ("telemetry_summary.csv", telemetry_summaries),
                         ("mode_clocks.csv", clocks),
                         ("sustained_segments.csv", segments)):
        write_csv(output/name, values)
    binary = next(v.decode().split()[0] for k,v in files.items() if k.endswith("binary_sha256.txt"))
    result = dict(source_archive_sha256=source_hash, binary_sha256_recorded_for_sustained=binary,
                  benchmark_rows=len(benchmark), repetition_rows=len(repetitions),
                  telemetry_rows=len(telemetry_rows), common_parameters={k:first[k] for k in COMMON},
                  kv_architecture=architecture, kv_bytes_per_cell=bytes_per_cell,
                  cpu_gpu_speedup=speedups, context=context, telemetry=telemetry_summaries,
                  clocks=clocks, sustained_segments=segments,
                  sustained_last_vs_first_pct=100*(segments[-1]["mean_tps"]/segments[0]["mean_tps"]-1),
                  sustained_measured_generation_s=sum(durations)/1e9,
                  validations=["per-test mean and sample SD recomputed from sample durations",
                               "common model and runtime controls consistent across all JSON rows",
                               "all expected tests and 160 sustained repetitions present",
                               "KV architecture formula matches all four allocation logs",
                               "all telemetry error logs empty"],
                  limitations=["build_commit is unknown in every JSON",
                               "CPU/GPU and context 15W status is from session record, not a per-run mode file",
                               "telemetry lacks actual GPU/EMC frequencies in this archive",
                               "telemetry samples use one-second-resolution local timestamps",
                               "power statistics cover whole-process windows, not aligned decode-only energy",
                               "mode runs have different startup RAM, swap, temperatures and execution times"])
    (output/"analysis_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    return result, benchmark, telemetry_rows, rates, durations


def plot_all(output, summary, benchmark, telemetry_rows, rates, durations):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.titleweight":"bold", "figure.facecolor":"white",
                         "axes.labelcolor":"#334155", "xtick.color":"#475569",
                         "ytick.color":"#475569", "savefig.facecolor":"white"})

    def finish(fig, filename, caption=None):
        if caption:
            fig.text(.5,.015,caption,ha="center",fontsize=9,color="#64748B")
        fig.savefig(output/filename,dpi=180,bbox_inches="tight")
        plt.close(fig)

    def get(run, test):
        return next(r for r in benchmark if r["run_id"] == run and r["test"] == test)

    fig, axes = plt.subplots(1,3,figsize=(12.2,4.2),layout="constrained")
    for ax,test,ratio in zip(axes,("pp128","pp512","tg64"),summary["cpu_gpu_speedup"]):
        pair = [get("cpu",test),get("gpu",test)]
        bars=ax.bar(["CPU","GPU"],[r["mean_tps"] for r in pair],
                    yerr=[r["sd_tps"] for r in pair],capsize=4,width=.58,
                    color=[PALETTE["cpu"],PALETTE["gpu"]],zorder=3)
        ax.bar_label(bars,labels=[f"{r['mean_tps']:.2f}" for r in pair],padding=5)
        ax.set_ylim(0,max(r["mean_tps"]+r["sd_tps"] for r in pair)*1.2)
        ax.set_title(f"{test.upper()} | {ratio['gpu_over_cpu']:.2f}x")
        ax.set_ylabel("Throughput (tokens/s)")
        ax.grid(axis="y",alpha=.18,zorder=0)
    fig.suptitle("Q4 CPU / GPU comparison | Jetson Orin NX, 15W, 4 CPU threads",fontsize=14)
    finish(fig,"cpu_gpu_comparison.png")

    ctx=summary["context"]
    fig, axes = plt.subplots(1,2,figsize=(11.2,4.5),layout="constrained")
    x=[r["history_tokens"] for r in ctx]
    axes[0].errorbar(x,[r["mean_tps"] for r in ctx],yerr=[r["sd_tps"] for r in ctx],
                     marker="o",color=PALETTE["gpu"],capsize=4,linewidth=2)
    for r in ctx:
        axes[0].annotate(f"{r['mean_tps']:.2f}",(r["history_tokens"],r["mean_tps"]),
                         xytext=(0,10),textcoords="offset points",ha="center")
    axes[0].set(ylabel="TG64 throughput (tokens/s)",ylim=(11.8,13.05),title="Decode speed")
    axes[1].plot(x,[r["allocated_kv_mib"] for r in ctx],marker="s",color=PALETTE["15W"],linewidth=2)
    for r in ctx:
        axes[1].annotate(f"{r['allocated_kv_mib']:.0f} MiB\n{r['allocated_cells']} slots",
                         (r["history_tokens"],r["allocated_kv_mib"]),xytext=(0,10),
                         textcoords="offset points",ha="center",fontsize=9)
    axes[1].set(ylabel="Allocated KV buffer (MiB)",ylim=(0,82),title="Allocated capacity, f16 K and V")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xlabel("Initial history (tokens)")
        ax.grid(alpha=.18)
    fig.suptitle("History depth | Q4 GPU, 15W, 64 new tokens per repetition",fontsize=14)
    finish(fig,"context_depth_kv.png")

    modes=["10W","15W","20W"]
    fig, axes = plt.subplots(1,3,figsize=(12.4,4.7))
    fig.subplots_adjust(left=.065,right=.98,bottom=.23,top=.79,wspace=.36)
    for ax,test in zip(axes[:2],("pp512","tg64")):
        rows=[get("power"+m[:-1],test) for m in modes]
        bars=ax.bar(modes,[r["mean_tps"] for r in rows],
                    yerr=[r["sd_tps"] for r in rows],capsize=4,width=.6,
                    color=[PALETTE[m] for m in modes],zorder=3)
        ax.bar_label(bars,labels=[f"{r['mean_tps']:.2f}" for r in rows],padding=7)
        ax.set_ylim(0,max(r["mean_tps"]+r["sd_tps"] for r in rows)*1.22)
        ax.set(title=test.upper(),ylabel="Throughput (tokens/s)")
        ax.grid(axis="y",alpha=.18,zorder=0)
    tele={r["run_id"]:r for r in summary["telemetry"]}
    means=[tele["power"+m[:-1]]["VDD_IN_mean_w"] for m in modes]
    peaks=[tele["power"+m[:-1]]["VDD_IN_peak_w"] for m in modes]
    bars=axes[2].bar(modes,means,color=[PALETTE[m] for m in modes],width=.6,label="Window mean",zorder=3)
    axes[2].bar_label(bars,labels=[f"{v:.2f}" for v in means],padding=5)
    axes[2].scatter(modes,peaks,color="#334155",marker="_",s=250,label="Window peak",zorder=4)
    axes[2].set(title="Module input power",ylabel="VDD_IN (W)",ylim=(0,18))
    axes[2].legend(frameon=False,fontsize=9,loc="upper left")
    axes[2].grid(axis="y",alpha=.18,zorder=0)
    fig.suptitle("Q4 power-mode comparison | common benchmark settings",fontsize=14,y=.95)
    finish(fig,"power_modes.png",
           "Power covers load, warm-up, PP and TG; startup RAM/swap/temperature differ. Error bars: sample SD (n=5).")

    fig, axes = plt.subplots(3,1,figsize=(11.5,9))
    fig.subplots_adjust(left=.095,right=.97,bottom=.10,top=.91,hspace=.45)
    cumulative=0
    centers=[]
    for ns in durations:
        centers.append((cumulative+ns/2)/1e9/60)
        cumulative+=ns
    axes[0].plot(centers,rates,color="#9DCBCB",linewidth=.8,label="Each 64-token repetition")
    rolling=[st.mean(rates[max(0,i-9):i+1]) for i in range(len(rates))]
    axes[0].plot(centers,rolling,color=PALETTE["gpu"],linewidth=2,label="Trailing mean (up to 10 runs)")
    axes[0].axhline(st.mean(rates),color="#64748B",linestyle="--",linewidth=1)
    axes[0].set(ylabel="TG64 (tokens/s)",xlabel="Cumulative measured generation time (min)",
                title="160 short generations; history resets between repetitions")
    axes[0].legend(frameon=False,fontsize=9,loc="lower right")
    rows=[r for r in telemetry_rows if r["run_id"]=="sustained20"]
    wall=[r["elapsed_wall_s"]/60 for r in rows]
    for sensor,color in (("gpu",PALETTE["20W"]),("cpu","#BB5265")):
        axes[1].plot(wall,[r[f"{sensor}_temp_c"] for r in rows],label=sensor.upper(),color=color,linewidth=1.5)
    axes[1].set(ylabel="Temperature (deg C)",xlabel="Telemetry elapsed wall time (min)")
    axes[1].legend(frameon=False,ncol=2,loc="lower right")
    axes[2].plot(wall,[r["VDD_IN_current_w"] for r in rows],color=PALETTE["15W"],linewidth=1)
    axes[2].set(ylabel="VDD_IN (W)",xlabel="Telemetry elapsed wall time (min)",ylim=(7.5,16))
    for ax in axes:
        ax.grid(alpha=.18)
    fig.suptitle("Sustained Q4 generation | 20W, 160 x TG64",fontsize=15)
    finish(fig,"sustained_stability.png",
           "Generation and telemetry use different clocks; traces are not aligned to individual kernel/repetition boundaries.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-archive",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--plots",action="store_true")
    args=parser.parse_args()
    summary, benchmark, samples, rates, durations=analyze(args.raw_archive,args.output)
    if args.plots:
        plot_all(args.output,summary,benchmark,samples,rates,durations)
    print(json.dumps({"output":str(args.output.resolve()),
                      "benchmark_rows":summary["benchmark_rows"],
                      "repetition_rows":summary["repetition_rows"],
                      "telemetry_rows":summary["telemetry_rows"],
                      "validation":"passed","plots":args.plots},ensure_ascii=False))


if __name__ == "__main__":
    main()
