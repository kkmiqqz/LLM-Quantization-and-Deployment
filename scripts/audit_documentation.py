"""Check note links, shell syntax and selected archived metrics; no GPU needed.

Does not modify historical scripts, measurements or model files.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics as st
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    root = args.root
    notes = sorted((root / "notes").glob("*.md"))
    docs = [root / "README.md", *notes]
    broken, shell_errors, fence_errors = [], [], []
    external_missing = []
    expected_external = {
        "llama.cpp/bench-results/pp512_f16_first.json",
        "llama.cpp/bench-results/pp512_q8_first.json",
    }
    links = blocks = 0
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text):
            if target.startswith(("http://", "https://", "#")):
                continue
            links += 1
            resolved = doc.parent / target.split("#")[0]
            if not resolved.exists():
                relative = str(resolved.resolve().relative_to(root.resolve()))
                if relative in expected_external:
                    external_missing.append(relative)
                else:
                    broken.append([str(doc.relative_to(root)), target])
        if sum(line.startswith("```") for line in text.splitlines()) % 2:
            fence_errors.append(str(doc.relative_to(root)))
        for i, block in enumerate(re.findall(r"^```bash\n(.*?)^```", text, re.S | re.M)):
            blocks += 1
            result = subprocess.run(["bash", "-n"], input=block, text=True, capture_output=True)
            if result.returncode:
                shell_errors.append([str(doc.relative_to(root)), i, result.stderr])
    metrics = {}
    for filename in ("3090_bench.json", "3090_bench_deep.json"):
        data = json.loads((root / "results" / filename).read_text())
        for row in data:
            # samples_ts are rounded; recompute full-precision rates from samples_ns.
            count = row["n_prompt"] + row["n_gen"]
            rates = [count * 1e9 / ns for ns in row["samples_ns"]]
            assert math.isclose(st.mean(rates), row["avg_ts"], abs_tol=1e-5), filename
            assert math.isclose(st.stdev(rates), row["stddev_ts"], abs_tol=1e-5), filename
        metrics[filename] = {"rows_verified": len(data)}
    with (root / "results/q8_huffman_all_4096.csv").open(encoding="utf-8-sig") as f:
        huffman = list(csv.DictReader(f))
    weights = sum(int(r["weights"]) for r in huffman)
    original = sum(int(r["original_q8_bytes"]) for r in huffman)
    estimated = sum(int(r["estimated_q8_bytes"]) for r in huffman)
    assert (len(huffman), weights, original, estimated) == (197, 1543569408, 1640042496, 1584890222)
    metrics["huffman"] = {"tensor_count": len(huffman), "integer_count": weights,
                          "saving_bytes": original - estimated,
                          "estimated_saving_pct": 100 * (1 - estimated / original)}
    with (root / "results/jetson_day4_20261203/request_samples.csv").open(encoding="utf-8-sig") as f:
        service = list(csv.DictReader(f))
    assert len(service) == 599 and all(r["ok"] == "True" for r in service)
    metrics["service"] = {"request_count": len(service),
                          "first_content_ms_mean": st.mean(float(r["ttft_ms"]) for r in service),
                          "full_response_ms_mean": st.mean(float(r["e2e_ms"]) for r in service)}
    sys.path.insert(0, str(root / "scripts"))
    from day11_vllm_analyze import analyze
    metrics["vllm_fp16_awq"] = analyze(root / "results/day11_vllm/20261204_115156_fp16_awq")
    kernels = {}
    for name in ("awq", "awq_marlin"):
        summary = json.loads((root / "results/day12_kernels/20261204_114908_repeatability"
                              / name / "summary.json").read_text())
        kernels[name] = {
            "natural_output_lengths": summary["natural_output_lengths"],
            "unique_token_sequences": summary["natural_unique_token_sequences"],
            "natural_stop_count": summary["natural_finish_reasons"].count("stop"),
        }
    assert kernels["awq"]["unique_token_sequences"] == 1
    assert kernels["awq_marlin"]["unique_token_sequences"] == 3
    metrics["kernel_repeatability"] = kernels
    status = "failed" if (broken or shell_errors or fence_errors) else (
        "passed_with_external_dependencies" if external_missing else "passed")
    report = {"status": status,
              "chapter_count": len(notes) - 1, "readme_count": 2,
              "relative_links_checked": links, "bash_blocks_syntax_checked": blocks,
              "broken_links": broken, "shell_errors": shell_errors, "fence_errors": fence_errors,
              "external_files_not_in_package": sorted(set(external_missing)),
              "metrics": metrics,
              "scope": "Local links, shell syntax, archived statistics; no model installation, GPU execution or live endpoint checks."}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
