"""Recompute natural-generation FP16/AWQ metrics from completed vLLM runs.

Uses Python's standard library. No model files or GPU are needed.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from day11_vllm_bench import summarize


def analyze(root):
    groups = {name: [] for name in ("source_fp16", "awq_eager")}
    sets = {name: set() for name in groups}
    loads = {name: 0 for name in groups}
    prompt_ids = None
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not (folder / "samples.json").is_file():
            continue
        info = json.loads((folder / "run_info.json").read_text())
        config = info["config"]
        if config not in groups:
            continue
        if prompt_ids is None:
            prompt_ids = info["prompt_token_ids"]
        if info["prompt_token_ids"] != prompt_ids:
            raise ValueError("Prompt IDs differ between runs")
        if not (info["dtype"] == "half" and info["enforce_eager"] is True
                and info["max_model_len"] == 512 and info["max_num_seqs"] == 4
                and info["gpu_memory_utilization"] == 0.4
                and info["enable_prefix_caching"] is False):
            raise ValueError("Unexpected benchmark parameters")
        expected_quant = None if config == "source_fp16" else "awq"
        if info["quantization"] != expected_quant:
            raise ValueError("Quantization configuration differs")
        gates = json.loads((folder / "functional_gates.json").read_text())
        if len(gates) != 3 or not all(gate["passed"] for gate in gates):
            raise ValueError("Missing or failed functional gate")
        samples = json.loads((folder / "samples.json").read_text())
        loads[config] += 1
        for batch in (1, 4):
            warmup = [row for row in samples if row["phase"] == "warmup"
                      and row["batch_size"] == batch]
            formal = [row for row in samples if row["phase"] == "formal"
                      and row["batch_size"] == batch]
            if len(warmup) != 1 or len(formal) != 5:
                raise ValueError("Expected one warmup and five formal batches per size")
            reference = warmup[0]["requests"][0]["generated_token_ids"]
            for row in formal:
                if row["wall_seconds"] <= 0 or len(row["requests"]) != batch:
                    raise ValueError("Invalid timing or request count")
                actual_count = sum(len(r["generated_token_ids"]) for r in row["requests"])
                if actual_count != row["output_tokens"]:
                    raise ValueError("Output token accounting mismatch")
                matches = all(r["generated_token_ids"] == reference for r in row["requests"])
                if matches != row["matches_first_warmup"]:
                    raise ValueError("Warmup agreement flag mismatch")
                if any(r["finish_reason"] != "stop" for r in row["requests"]):
                    raise ValueError("A formal natural-generation request did not stop naturally")
                sets[config].update(tuple(r["generated_token_ids"]) for r in row["requests"])
            groups[config].extend(formal)
    if any(value != 2 for value in loads.values()):
        raise ValueError("Expected two independent loads for each configuration")
    combined = {}
    for config, samples in groups.items():
        combined[config] = {}
        for batch in (1, 4):
            rows = [row for row in samples if row["batch_size"] == batch]
            if len(rows) != 10:
                raise ValueError("Expected ten formal batches per configuration and size")
            combined[config][str(batch)] = summarize(rows)
    stored_path = root / "comparison.json"
    if stored_path.is_file():
        stored = json.loads(stored_path.read_text())
        stored = stored.get("configurations", stored)
        for config in groups:
            for batch in ("1", "4"):
                for metric in ("wall_ms_mean", "wall_ms_sample_std", "output_tokens_per_second"):
                    if not math.isclose(combined[config][batch][metric], stored[config][batch][metric],
                                        rel_tol=1e-11, abs_tol=1e-9):
                        raise ValueError(f"Archived summary mismatch: {config}/{batch}/{metric}")
    return {"input_token_count": len(prompt_ids), "configurations": combined,
            "independent_loads": loads,
            "formal_batches": sum(len(v) for v in groups.values()),
            "formal_requests": sum(row["batch_size"] for rows in groups.values() for row in rows),
            "unique_formal_token_sequences": {name: len(value) for name, value in sets.items()},
            "scope": "Local synchronous generate wall time; excludes load and input tokenization; includes prefill and decode."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.results)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "benchmark_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    fields = ["config", "batch_size", "measurements", "requests", "input_tokens",
              "output_tokens_per_request", "wall_ms_mean", "wall_ms_sample_std",
              "wall_ms_median", "output_tokens_per_second", "unique_token_sequences"]
    with (args.output / "benchmark_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for config, batches in report["configurations"].items():
            for batch, summary in batches.items():
                writer.writerow({
                    "config": config, "batch_size": batch,
                    "measurements": summary["measurements"],
                    "requests": int(batch) * summary["measurements"],
                    "input_tokens": report["input_token_count"],
                    "output_tokens_per_request": "/".join(map(str, summary["output_lengths_per_request"])),
                    **{key: summary[key] for key in fields if key in summary},
                    "unique_token_sequences": report["unique_formal_token_sequences"][config],
                })
                print(f"{config} batch={batch}: {summary['wall_ms_mean']:.2f}"
                      f" ± {summary['wall_ms_sample_std']:.2f} ms; "
                      f"{summary['output_tokens_per_second']:.2f} output token/s")


if __name__ == "__main__":
    main()
