"""Summarize the collected Day 3 requests; optional plots use matplotlib."""
import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path


GROUPS = [
    ("short_no_cache", "stream_20261202_133447", "38 tokens\nNo reuse", 38, 0),
    ("long_no_cache", "stream_long_20261202_133857", "285 tokens\nNo reuse", 285, 0),
    ("long_cached", "stream_cached_20261202_134309", "285 tokens\n284 reused", 285, 284),
]


def stats(values):
    return dict(mean=st.mean(values), stdev=st.stdev(values),
                median=st.median(values), min=min(values), max=max(values))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(raw, output, plots=False):
    output.mkdir(parents=True, exist_ok=True)
    samples, summaries, details = [], [], {}
    for key, folder, label, prompt_n, cached_n in GROUPS:
        directory = raw / folder
        request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
        assert request["cache_prompt"] == bool(cached_n), key
        assert request["stream"] is True, key
        rows = []
        for index in range(6):
            r = json.loads((directory / f"request_{index:02d}.json").read_text(encoding="utf-8"))
            events = json.loads((directory / f"request_{index:02d}_events.json").read_text(encoding="utf-8"))
            sse = (directory / f"request_{index:02d}.sse").read_text(encoding="utf-8")
            raw_events = [line[5:].strip() for line in sse.splitlines() if line.startswith("data:")]
            assert raw_events[-1] == "[DONE]", (key, index)
            assert [json.loads(e) for e in raw_events[:-1]] == [e["data"] for e in events]
            first = None
            texts = []
            for event in events:
                for choice in event["data"].get("choices") or []:
                    text = (choice.get("delta") or {}).get("content")
                    if isinstance(text, str) and text:
                        if first is None:
                            first = event["elapsed_ms"]
                        texts.append(text)
            assert first is not None and math.isclose(first, r["ttft_ms"], abs_tol=1e-6)
            assert "".join(texts) == r["text"]
            assert r["prompt_tokens"] == prompt_n and r["cached_tokens"] == cached_n
            assert r["timings"]["prompt_n"] == prompt_n - cached_n
            assert r["finish_reason"] == "stop" and r["warmup"] == (index == 0)
            row = dict(group=key, index=index, warmup=r["warmup"],
                       prompt_tokens=r["prompt_tokens"], processed_prompt_tokens=r["timings"]["prompt_n"],
                       cached_tokens=r["cached_tokens"], completion_tokens=r["completion_tokens"],
                       ttft_ms=r["ttft_ms"], e2e_ms=r["e2e_ms"],
                       server_prompt_ms=r["timings"]["prompt_ms"],
                       server_generation_ms=r["timings"]["predicted_ms"], server_tps=r["server_tps"],
                       finish_reason=r["finish_reason"], response_text=r["text"],
                       raw_record=f"raw/results/day3_service/{folder}/request_{index:02d}.json")
            samples.append(row)
            rows.append(row)
        measured = rows[1:]
        original = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        metrics = {name: stats([r[name] for r in measured]) for name in (
            "ttft_ms", "e2e_ms", "server_prompt_ms", "server_generation_ms", "server_tps")}
        for name in ("ttft_ms", "e2e_ms"):
            for statistic, value in metrics[name].items():
                assert math.isclose(value, original[name][statistic], abs_tol=1e-6)
        assert len({r["response_text"] for r in measured}) == 1
        summary = dict(group=key, runs=5, prompt_tokens=prompt_n, cached_tokens=cached_n,
                       processed_prompt_tokens=prompt_n-cached_n,
                       completion_tokens=measured[0]["completion_tokens"])
        for name, values in metrics.items():
            summary.update({f"{name}_{statistic}": value for statistic, value in values.items()})
        summary["ttft_cv_percent"] = 100 * metrics["ttft_ms"]["stdev"] / metrics["ttft_ms"]["mean"]
        summaries.append(summary)
        details[key] = dict(label=label, metrics=metrics, samples=rows, request=request)
    a, b, c = summaries
    assert details["long_no_cache"]["request"]["messages"] == details["long_cached"]["request"]["messages"]
    assert details["long_no_cache"]["samples"][1]["response_text"] == details["long_cached"]["samples"][1]["response_text"]
    comparisons = dict(
        long_vs_short_ttft_ratio=b["ttft_ms_mean"] / a["ttft_ms_mean"],
        long_vs_short_ttft_added_ms=b["ttft_ms_mean"] - a["ttft_ms_mean"],
        cache_ttft_saved_ms=b["ttft_ms_mean"] - c["ttft_ms_mean"],
        cache_ttft_reduction_percent=100 * (1-c["ttft_ms_mean"] / b["ttft_ms_mean"]),
        cache_ttft_speedup=b["ttft_ms_mean"] / c["ttft_ms_mean"],
        cache_e2e_saved_ms=b["e2e_ms_mean"] - c["e2e_ms_mean"],
        cache_e2e_reduction_percent=100 * (1-c["e2e_ms_mean"] / b["e2e_ms_mean"]),
        cache_server_prompt_saved_ms=b["server_prompt_ms_mean"] - c["server_prompt_ms_mean"],
        cache_server_tps_change_percent=100 * (c["server_tps_mean"] / b["server_tps_mean"] - 1),
    )
    write_csv(output / "request_samples.csv", samples)
    write_csv(output / "service_summary.csv", summaries)
    write_csv(output / "comparison.csv", [comparisons])
    report = dict(groups=details, comparisons=comparisons,
                  measurement="client first nonempty content event; completion at SSE [DONE]",
                  warmups=3, measured_requests=15)
    (output / "analysis_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if plots:
        plot(details, output)
    print(json.dumps(dict(groups=summaries, comparisons=comparisons), ensure_ascii=False, indent=2))


def plot(details, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#497ba6", "#de9752", "#55a17d"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4), layout="constrained")
    for ax, metric, scale, title, ylabel in zip(
        axes, ["ttft_ms", "e2e_ms", "server_tps"], [1, 0.001, 1],
        ["First content latency", "Complete response latency", "Server generation throughput"],
        ["Milliseconds", "Seconds", "Tokens / second"]
    ):
        for x, ((_, group), color) in enumerate(zip(details.items(), colors)):
            m = group["metrics"][metric]
            ax.bar(x, m["mean"]*scale, yerr=m["stdev"]*scale, color=color, alpha=.85,
                   width=.6, capsize=4, error_kw={"linewidth": 1})
            ax.scatter([x + (i-2)*.045 for i in range(5)],
                       [r[metric]*scale for r in group["samples"][1:]],
                       s=18, color="#263238", zorder=3)
            ax.annotate(f'{m["mean"]*scale:.2f}', (x, (m["mean"]+m["stdev"])*scale),
                        xytext=(0, 7), textcoords="offset points", ha="center", fontsize=10)
        ax.set_xticks(range(3), [g["label"] for g in details.values()])
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ax.get_ylim()[1]*1.15)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Qwen2.5-1.5B Q4_K_M | Jetson Orin NX | 20W | One request slot", fontsize=13)
    fig.supxlabel("Mean +/- sample SD; dots show all 5 measured requests; warm-ups excluded", fontsize=10)
    fig.savefig(output / "service_comparison.png", dpi=180)
    plt.close(fig)
    group = details["long_cached"]
    fig, ax = plt.subplots(figsize=(7.8, 4.1), layout="constrained")
    for metric, label, marker in [("ttft_ms", "Client first content", "o"),
                                  ("server_prompt_ms", "Server prompt processing", "s")]:
        ax.plot(range(1, 6), [r[metric] for r in group["samples"][1:]],
                marker=marker, label=label, linewidth=1.8)
    ax.set(xticks=range(1, 6), xlabel="Measured request", ylabel="Milliseconds",
           title="Same 285-token prompt; 284 tokens reused in every request")
    ax.set_ylim(0, 125)
    ax.grid(alpha=.2)
    ax.legend(loc="upper left")
    fig.savefig(output / "cache_request_latency.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / "results/jetson_day3_20261202"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=default / "raw/results/day3_service")
    parser.add_argument("--output", type=Path, default=default)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    analyze(args.raw, args.output, args.plots)
