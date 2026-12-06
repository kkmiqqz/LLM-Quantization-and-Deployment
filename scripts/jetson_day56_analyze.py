#!/usr/bin/env python3
"""Summarize the archived Day5/6 measurements without requiring a GPU or model.

Reads extracted raw/jetson and raw/server3090 inside --results. Original inputs
are never modified. Statistics are recomputed from individual requests; resource
windows follow the experiment drivers' archived comparison.json definitions.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as st

MIB = 1024**2
KV_BYTES_PER_TOKEN = 2 * 28 * 2 * 128 * 2


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def stats(values):
    return {"n": len(values), "mean": st.mean(values), "stdev": st.stdev(values),
            "median": st.median(values), "min": min(values), "max": max(values)}


def close(a, b):
    if not math.isclose(a, b, abs_tol=1e-6, rel_tol=1e-8):
        raise ValueError(f"Statistics mismatch: {a} != {b}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] /
                   "results/jetson_day56_20261204")
    p.add_argument("--plots", action="store_true")
    args = p.parse_args()
    out = args.results
    j, s = out / "raw/jetson", out / "raw/server3090"
    perf = j / "results/day5_ort"
    archive_hashes = {}
    for a in out.glob("*.tar.gz"):
        actual = hashlib.sha256(a.read_bytes()).hexdigest()
        expected = a.with_name(a.name + ".sha256").read_text().split()[0]
        if actual != expected:
            raise ValueError(f"Archive checksum mismatch: {a.name}")
        archive_hashes[a.name] = actual

    groups = [("baseline_off", perf / "bench_20261203_163046", None)]
    graph = perf / "graph_compare_20261203_163827"
    groups += [("graph_" + mode, graph / mode, None) for mode in ("all", "off")]
    for directory in ("spin_compare_20261203_174646", "thread_compare_20261203_211733"):
        root = perf / directory
        groups += [(row["case"], root / row["case"], row) for row in read(root / "comparison.json")["cases"]]
    context = perf / "context_20261204_112317"
    contexts = read(context / "comparison.json")["cases"]
    groups += [(f"input_{row['input_tokens']}", context / f"input_{row['input_tokens']}", row)
               for row in contexts]

    run_rows, sample_rows, pools = [], [], {}
    for name, root, resource in groups:
        records = [read(f) for f in sorted(root.glob("request_*.json"))]
        if len(records) != 6 or sum(not r["warmup"] for r in records) != 5:
            raise ValueError(f"Unexpected repeat counts: {root}")
        for r in records:
            steps = r["steps"]
            n = len(r["generated_token_ids"])
            close(r["first_token_ms"], steps[0]["token_selected_elapsed_ms"])
            close(r["generation_ms"], steps[-1]["token_selected_elapsed_ms"])
            close(r["decode_tps"], (n - 1) * 1000 / (r["generation_ms"] - r["first_token_ms"]))
            assert n == r["output_tokens_including_eos"] == len(steps)
            sample_rows.append({"group": name, "source": str(root.relative_to(out)),
                               **{k: r[k] for k in ("index", "warmup", "start_unix_s", "prompt_tokens",
                                  "output_tokens_including_eos", "first_token_ms", "generation_ms", "decode_tps",
                                  "finish_reason")}})
        formal = [r for r in records if not r["warmup"]]
        metrics = {key: stats([r[key] for r in formal]) for key in ("first_token_ms", "generation_ms", "decode_tps")}
        old = read(root / "summary.json")["metrics"]
        for key in metrics:
            for metric in ("mean", "stdev", "median", "min", "max"):
                close(metrics[key][metric], old[key][metric])
        row = {"group": name, "formal_n": 5, "input_tokens": formal[0]["prompt_tokens"],
               "output_tokens_including_eos": formal[0]["output_tokens_including_eos"],
               "all_formal_tokens_equal": all(r["generated_token_ids"] == formal[0]["generated_token_ids"] for r in formal),
               "all_match_warmup": all(r["generated_token_ids"] == records[0]["generated_token_ids"] for r in formal)}
        for key, value in metrics.items():
            row.update({f"{key}_{k}": v for k, v in value.items()})
        if resource:
            for key in ("module_power_mean_w", "online_cpu_mean_utilization_pct", "process_cpu_core_equivalents",
                        "cpu_temperature_peak_c", "gpu_temperature_peak_c", "observed_gpu_frequencies_mhz",
                        "observed_nonzero_cooling_states_except_surface_alert", "minimum_mem_available_mib"):
                if key in resource:
                    row[key] = resource[key]
        run_rows.append(row)
        if name.startswith("spin_"):
            pool = "spin_on" if name.startswith("spin_on") else "spin_off"
        elif name.startswith("threads"):
            pool = name.split("_")[0]
        else:
            pool = None
        if pool:
            pools.setdefault(pool, []).extend(formal)
        mode_root = root if (root / "power_mode.txt").exists() else root.parent
        mode = (mode_root / "power_mode.txt").read_text()
        assert "NV Power Mode: 20W" in mode, name
    pooled_rows = []
    for name, formal in pools.items():
        row = {"group": name, "formal_n": len(formal)}
        for key in ("first_token_ms", "generation_ms", "decode_tps"):
            row.update({f"{key}_{k}": v for k, v in stats([r[key] for r in formal]).items()})
        pooled_rows.append(row)
    write_csv(out / "performance_runs.csv", run_rows)
    write_csv(out / "performance_samples.csv", sample_rows)
    write_csv(out / "cpu_options_pooled.csv", pooled_rows)

    context_rows = []
    for c in contexts:
        root = context / f"input_{c['input_tokens']}"
        formal = [read(f) for f in sorted(root.glob("request_*.json")) if not read(f)["warmup"]]
        n = c["input_tokens"]
        counters = {k: sum(r["vmstat_after"][k] - r["vmstat_before"][k] for r in formal)
                    for k in ("pswpin", "pswpout", "pgmajfault", "oom_kill")}
        assert counters == c["formal_vmstat_delta_sum"]
        for r in formal:
            assert r["final_kv_length"] == n + r["output_tokens_including_eos"] - 1
            assert r["logical_kv_prefill_bytes"] == n * KV_BYTES_PER_TOKEN
            assert r["logical_kv_final_bytes"] == r["final_kv_length"] * KV_BYTES_PER_TOKEN
        context_rows.append({"input_tokens": n, "prefill_logical_kv_mib": n * KV_BYTES_PER_TOKEN / MIB,
                             "full_logits_mib": n * 151936 * 2 / MIB,
                             "final_kv_length": formal[0]["final_kv_length"],
                             **counters, "counter_scope": "system-wide, summed formal request windows",
                             **{k: c[k] for k in ("minimum_mem_available_mib", "peak_swap_used_mib",
                                "observed_gpu_mhz", "observed_nonzero_throttle_states", "module_power_mean_w",
                                "cpu_peak_c", "gpu_peak_c")}})
    write_csv(out / "context_resources.csv", context_rows)

    val = perf / "validate_20261203_213411"
    hf_root = s / "results/jetson_day5_hf_reference_sdpa_20261204_042139"
    hf = read(hf_root / "comparison.json")["cases"]
    eq_rows = []
    for h in hf:
        off, all_ = (read(val / mode / f"{h['id']}.json") for mode in ("off", "all"))
        assert off["prompt_token_ids"] == all_["prompt_token_ids"] == h["prompt_token_ids"]
        eq_rows.append({"id": h["id"], "same_prompt_ids": True,
                        "ort_off_all_same_ids": off["generated_token_ids"] == all_["generated_token_ids"],
                        "hf_ort_same_ids": h["hf_generated_token_ids"] == off["generated_token_ids"],
                        "automatic_check": off["task_check"], "answer": off["answer"],
                        "output_tokens_including_eos": len(off["generated_token_ids"])})
    write_csv(out / "source_equivalence.csv", eq_rows)
    diag = read(s / "results/jetson_day5_hf_diagnose_20261204_040957/comparison.json")
    write_csv(out / "hf_diagnostics.csv", [{"variant": d["variant"],
              **{k: d["diagnostic"][k] for k in ("actual_attention", "nonfinite_parameters", "direct_last_logits",
                  "generate_first_token_id", "generate_first_token_text")}} for d in diag])

    final = j / "results/final_checks/check_20261204_132306"
    cap_rows = []
    for cap in read(final / "capacity_summary.json"):
        n = cap["requested_context"]
        root = final / f"capacity_{n}"
        matches = re.findall(r"(\S+) KV buffer size\s*=\s*([\d.]+) MiB", (root / "server.log").read_text())
        last = {device: float(value) for device, value in matches}
        slots = read(root / "slots_after.json")
        assert slots[0]["n_ctx"] == n
        close(sum(last.values()), n * KV_BYTES_PER_TOKEN / MIB)
        memory = read(root / "memory_after_short_request.json")
        rss = st.median(v["server_rss_kib"] for v in memory) / 1024
        available = st.median(v["mem_available_kib"] for v in memory) / 1024
        close(rss, cap["server_rss_median_mib"])
        close(available, cap["available_memory_median_mib"])
        cap_rows.append({"context_capacity": n, "reported_kv_mib": sum(last.values()),
                         "theoretical_kv_mib": n * KV_BYTES_PER_TOKEN / MIB,
                         "server_rss_median_mib": rss, "mem_available_median_mib": available,
                         "prompt_tokens": cap["prompt_tokens"], "completion_tokens": cap["completion_tokens"],
                         "cached_tokens": cap["cached_tokens"]})
    write_csv(out / "kv_capacity.csv", cap_rows)
    functional = read(final / "functional_2048/functional_summary.json")
    http_rows = [{k: c[k] for k in ("id", "question", "expected", "api_success", "task_check", "answer",
                 "cached_tokens", "finish_reason", "usage")} for c in functional["cases"]]
    write_csv(out / "http_functional.csv", http_rows)

    ppl_root = s / "results/quant_quality_ppl_20261204_045759"
    ppl_rows = []
    for label in ("f16", "q8", "q4"):
        log = (ppl_root / f"ppl_{label}.log").read_text()
        value, uncertainty = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", log).groups()
        chunks = int(re.search(r"perplexity over (\d+) chunks", log).group(1))
        ppl_rows.append({"model": label, "ppl": float(value), "tool_reported_uncertainty": float(uncertainty),
                         "chunks": chunks, "context": 512})
    for row in ppl_rows:
        row["relative_to_f16_pct"] = (row["ppl"] / ppl_rows[0]["ppl"] - 1) * 100
    write_csv(out / "ppl.csv", ppl_rows)
    json_rows = read(s / "results/quant_quality_json_20261204_050326/summary.json")["cases"]
    for c in json_rows:
        try:
            parsed = json.loads(c["answer"])
            strict = isinstance(parsed, dict)
        except json.JSONDecodeError:
            strict = False
        assert strict == c["strict_json_object"]
    write_csv(out / "json_extraction.csv", [{k: c[k] for k in ("model", "api_success", "answer",
               "finish_reason", "strict_json_object", "exact_fields_match", "parse_error")} for c in json_rows])

    result = {"input_archive_sha256": archive_hashes, "performance_groups": len(run_rows),
              "performance_requests_including_warmup": len(sample_rows),
              "formal_performance_requests": sum(not r["warmup"] for r in sample_rows),
              "ort_graph_equivalent_cases": sum(r["ort_off_all_same_ids"] for r in eq_rows),
              "hf_ort_equivalent_cases": sum(r["hf_ort_same_ids"] for r in eq_rows),
              "http_api_successes": sum(r["api_success"] for r in http_rows),
              "http_automatic_passes": sum(r["task_check"] is True for r in http_rows),
              "http_automatic_cases": sum(r["task_check"] is not None for r in http_rows),
              "excluded": ["spin_compare_20261203_171230: MAXN, aborted before performance measurement",
                           "HF eager runs 040108/041711/041826: invalid reference; diagnosis found NaN logits"],
              "notes": ["Sample standard deviations are not confidence intervals.",
                        "Resource comparison fields use the original drivers' window definitions; system-wide counters.",
                        "Missing telemetry is left absent; no missing frequency is converted to zero.",
                        "CPU average is system-wide; process_cpu_core_equivalents is a different metric.",
                        "PPL +/- is the tool's estimate, not repeat-to-repeat sample standard deviation."]}
    write_json(out / "analysis_summary.json", result)
    if args.plots:
        plots(out, run_rows, cap_rows, ppl_rows)
    print(json.dumps({k: v for k, v in result.items() if k not in ("excluded", "notes")}, ensure_ascii=False, indent=2))


def plots(out, rows, capacity, ppl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc") if Path(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").exists() else None
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
    by = {r["group"]: r for r in rows}
    colors = ["#5b7e99", "#299a86"]
    def save(fig, filename):
        fig.savefig(out / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))
    for ax, key, label in zip(axes, ("first_token_ms", "generation_ms", "decode_tps"),
                              ("首 token 延迟 (ms)", "生成耗时 (ms)", "Decode (token/s)")):
        y = [by["graph_" + m][key + "_mean"] for m in ("off", "all")]
        sd = [by["graph_" + m][key + "_stdev"] for m in ("off", "all")]
        ax.bar(["OFF", "ALL"], y, yerr=sd, capsize=4, color=colors, width=.55)
        ax.set_ylabel(label)
        ax.set_ylim(0, max(y) * 1.35)
        for i, value in enumerate(y): ax.text(i, value + max(y)*.065, f"{value:.2f}", ha="center")
    fig.suptitle("ORT 图优化对照：同一38-token输入，32-token输出（含EOS）")
    fig.text(.5, -.03, "每组5次；误差线为样本标准差。顺序为 ALL → OFF。", ha="center")
    fig.tight_layout()
    save(fig, "graph_optimization.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7))
    for i, names in enumerate((("spin_on_1", "spin_off_1", "spin_off_2", "spin_on_2"),
                               ("threads4_1", "threads1_1", "threads1_2", "threads4_2"))):
        labels = ["开①", "关①", "关②", "开②"] if i == 0 else ["4线程①", "1线程①", "1线程②", "4线程②"]
        for ax, key, title in ((axes[i, 0], "generation_ms_mean", "生成耗时 (ms)"),
                               (axes[i, 1], "module_power_mean_w", "模块输入功率 (W)")):
            vals = [by[n][key] for n in names]
            ax.plot(labels, vals, "o-", color=colors[i])
            if key.startswith("generation"):
                ax.errorbar(labels, vals, yerr=[by[n]["generation_ms_stdev"] for n in names], fmt="none", capsize=4, color=colors[i])
                ax.set_ylim(4400, 4800)
            else: ax.set_ylim(12.5, 15)
            ax.set_ylabel(title)
            ax.grid(axis="y", alpha=.2)
    axes[0, 0].set_title("intra-op 忙等：开 → 关 → 关 → 开")
    axes[1, 0].set_title("intra-op 线程：4 → 1 → 1 → 4（忙等关）")
    fig.suptitle("CPU配置对照：当前负载下收益很小")
    fig.tight_layout()
    save(fig, "cpu_options.png")

    lengths = [128, 512, 1024]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, key, title in ((axes[0], "first_token_ms", "首 token 延迟 (ms)"),
                            (axes[1], "generation_ms", "生成耗时 (ms)"),
                            (axes[2], "decode_tps", "Decode (token/s)")):
        vals = [by[f"input_{n}"][key + "_mean"] for n in lengths]
        sd = [by[f"input_{n}"][key + "_stdev"] for n in lengths]
        ax.errorbar(lengths, vals, yerr=sd, fmt="o-", capsize=4, color=colors[1])
        ax.set_xticks(lengths)
        ax.set_xlabel("完整输入 token 数")
        ax.set_ylabel(title)
        ax.grid(alpha=.2)
    fig.suptitle("长输入对照：每档输出34 token（含EOS）")
    fig.text(.5, -.025, "系统换页与远程桌面后台负载存在；曲线不代表隔离后的纯算子性能。", ha="center")
    fig.tight_layout()
    save(fig, "context_length.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
    x = [r["context_capacity"] for r in capacity]
    axes[0].plot(x, [r["theoretical_kv_mib"] for r in capacity], "--", color="#444444", label="理论")
    axes[0].scatter(x, [r["reported_kv_mib"] for r in capacity], color=colors[1], s=45, label="日志分配")
    axes[0].set_ylabel("FP16 KV buffer (MiB)")
    axes[1].plot(x, [r["server_rss_median_mib"] for r in capacity], "o-", color=colors[0])
    axes[1].set_ylabel("服务进程 RSS 中位数 (MiB)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xlabel("配置上下文容量 (token)")
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle("同一38-token短请求：容量预分配与实际历史长度不同")
    fig.tight_layout()
    save(fig, "kv_capacity.png")

    fig, ax = plt.subplots(figsize=(6.8, 4))
    y = [r["ppl"] for r in ppl]
    ax.bar(["FP16", "Q8_0", "Q4_K_M"], y, yerr=[r["tool_reported_uncertainty"] for r in ppl],
           color=[colors[0], colors[1], "#d69956"], capsize=5, width=.55)
    ax.set_ylim(0, 19)
    ax.set_ylabel("PPL（较低更好）")
    ax.set_title("同一小语料：2个chunk，context=512")
    for i, v in enumerate(y): ax.text(i, v + 2.1, f"{v:.4f}", ha="center")
    fig.text(.5, -.01, "误差线为工具报告的估计不确定度；不等同于模型间差异的显著性检验。", ha="center", fontsize=9)
    fig.tight_layout()
    save(fig, "quantization_ppl.png")


if __name__ == "__main__":
    main()
