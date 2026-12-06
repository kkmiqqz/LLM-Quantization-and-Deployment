"""Natural-EOS vLLM benchmark after AWQ tied-weight repair.

Measures synchronous local generate() wall time with pretokenized input IDs.
Includes scheduling, prefill, decode and output handling; excludes model load
and input tokenization. This is neither HTTP TTFT nor decode-only throughput.
Each configuration runs in a fresh process, twice in reversed order.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

CONFIGS = {
    "source_fp16": (None, True),
    "awq_eager": ("awq", True),
    "marlin_eager": ("awq_marlin", True),
    "marlin_graph": ("awq_marlin", False),
}
QUESTION = "请用两句话解释什么是模型量化。"
GATES = [
    ("1+1等于几？只回答数字。", "2"),
    ("7乘8等于几？只回答数字。", "56"),
    ("Answer with only the numeral: 12 minus 5.", "7"),
]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def summarize(rows):
    if not rows:
        raise ValueError("No formal measurements")
    elapsed = [row["wall_seconds"] for row in rows]
    return {
        "measurements": len(rows),
        "batch_size": rows[0]["batch_size"],
        "wall_ms_mean": statistics.mean(elapsed) * 1000,
        "wall_ms_sample_std": statistics.stdev(elapsed) * 1000 if len(rows) > 1 else 0,
        "wall_ms_median": statistics.median(elapsed) * 1000,
        "output_tokens_per_second": sum(row["output_tokens"] for row in rows) / sum(elapsed),
        "output_lengths_per_request": sorted({len(r["generated_token_ids"])
                                               for row in rows for r in row["requests"]}),
        "finish_reasons": sorted({r["finish_reason"]
                                  for row in rows for r in row["requests"]}),
        "all_match_first_warmup": all(row["matches_first_warmup"] for row in rows),
    }


def gpu_snapshot(path):
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15)
        path.write_text(result.stdout + result.stderr)
    except Exception as error:
        path.write_text(repr(error))


def worker(args):
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    if vllm.__version__ != "0.5.4":
        raise RuntimeError("This script targets the recorded vLLM 0.5.4 environment")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    quantization, eager = CONFIGS[args.config]
    model = args.hf_dir if quantization is None else args.awq_dir
    model_config = json.loads((model / "config.json").read_text())
    gpu_snapshot(args.output / "nvidia_smi_before.txt")
    tokenizer = AutoTokenizer.from_pretrained(str(args.hf_dir), local_files_only=True)
    model_tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)

    def ids_for(question):
        messages = [{"role": "user", "content": question}]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        other = model_tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if ids != other:
            raise RuntimeError("Source and AWQ chat-template input IDs differ")
        return list(ids)

    prompt_ids = ids_for(QUESTION)
    info = {
        "python": sys.version, "executable": sys.executable,
        "architecture": platform.machine(), "torch": torch.__version__,
        "vllm": vllm.__version__, "transformers": importlib.metadata.version("transformers"),
        "gpu": torch.cuda.get_device_name(0), "config": args.config,
        "model": str(model.resolve()), "model_config": model_config,
        "dtype": "half", "quantization": quantization, "enforce_eager": eager,
        "max_model_len": 512, "gpu_memory_utilization": 0.4,
        "max_num_seqs": 4, "enable_prefix_caching": False, "seed": 42,
        "sampling": {"temperature": 0.0, "max_tokens": 64, "ignore_eos": False},
        "question": QUESTION, "prompt_token_ids": prompt_ids,
        "eos_token_ids": {"model_config": model_config.get("eos_token_id"),
                          "model_tokenizer": model_tokenizer.eos_token_id,
                          "source_tokenizer": tokenizer.eos_token_id},
        "diagnostic_logging_version": 2,
        "warmups_per_batch": 1, "formal_repeats_per_batch": 5,
        "batch_order": [1, 4] if args.pass_number == 1 else [4, 1],
        "timing_scope": __doc__,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    repair_record = model / "tied_weight_repair.json"
    if quantization is not None:
        if not repair_record.is_file():
            raise RuntimeError("AWQ benchmark requires the separately repaired checkpoint")
        info["repair_record"] = json.loads(repair_record.read_text())
    save(args.output / "run_info.json", info)
    print(f"配置={args.config} | 输入={len(prompt_ids)} token | 正常EOS停止", flush=True)
    started = time.perf_counter()
    llm = LLM(model=str(model), tokenizer=str(model), quantization=quantization,
              dtype="half", max_model_len=512, gpu_memory_utilization=0.4,
              max_num_seqs=4, tensor_parallel_size=1, enable_prefix_caching=False,
              enforce_eager=eager, trust_remote_code=False, seed=42)
    torch.cuda.synchronize()
    info["load_seconds"] = time.perf_counter() - started
    save(args.output / "run_info.json", info)
    sampling = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=False)
    generation_number = 0

    def generate(ids, batch_size):
        nonlocal generation_number
        generation_number += 1
        prompts = [{"prompt_token_ids": list(ids)} for _ in range(batch_size)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        errors = []
        if len(outputs) != batch_size:
            errors.append("Unexpected number of completed requests")
        requests = []
        for output in outputs:
            if list(output.prompt_token_ids) != ids or len(output.outputs) != 1:
                errors.append("Unexpected prompt or output multiplicity")
            for generated in output.outputs:
                token_ids = list(generated.token_ids)
                request = {
                    "generated_token_ids": token_ids, "text": generated.text,
                    "text_with_special_tokens": model_tokenizer.decode(
                        token_ids, skip_special_tokens=False),
                    "finish_reason": generated.finish_reason,
                    "stop_reason": getattr(generated, "stop_reason", None),
                    "actual_prompt_token_ids": list(output.prompt_token_ids),
                }
                requests.append(request)
                if not token_ids or all(token == 0 for token in token_ids):
                    errors.append("Empty output or repeated token-zero failure")
                if generated.finish_reason != "stop":
                    errors.append(f"Non-natural stop: reason={generated.finish_reason!r}, "
                                  f"output_tokens={len(token_ids)}")
        row = {"batch_size": batch_size, "wall_seconds": elapsed,
               "output_tokens": sum(len(r["generated_token_ids"]) for r in requests),
               "requests": requests}
        # Keep raw evidence BEFORE checking quality or stop conditions.
        # Logging is outside the measured generate() interval.
        diagnostic_file = args.output / f"raw_generation_{generation_number:03d}.json"
        save(diagnostic_file, {"generation_number": generation_number,
                              "expected_prompt_token_ids": ids,
                              "prompt_with_special_tokens": tokenizer.decode(
                                  ids, skip_special_tokens=False),
                              "validation_errors": errors, **row})
        if errors:
            for request in requests:
                print("异常回答：", repr(request["text"]), flush=True)
                print("保留特殊标记：", repr(request["text_with_special_tokens"]), flush=True)
                print("结束原因：", request["finish_reason"],
                      "| stop_reason：", request["stop_reason"],
                      "| 输出token数：", len(request["generated_token_ids"]), flush=True)
                print("输出token ID：", request["generated_token_ids"], flush=True)
            print("原始记录：", diagnostic_file, flush=True)
            raise RuntimeError("; ".join(errors))
        return row

    gates = []
    for question, expected in GATES:
        result = generate(ids_for(question), 1)
        actual = result["requests"][0]["text"].strip()
        gates.append({"question": question, "expected": expected,
                      "actual": actual, "passed": actual == expected})
        save(args.output / "functional_gates.json", gates)
        if actual != expected:
            raise RuntimeError("Arithmetic functional gate failed; timing aborted")
    rows = []
    for batch_size in info["batch_order"]:
        warmup = generate(prompt_ids, batch_size)
        reference_ids = warmup["requests"][0]["generated_token_ids"]
        warmup["phase"] = "warmup"
        rows.append(warmup)
        save(args.output / "samples.json", rows)
        print(f"batch={batch_size} | 预热完成 | 输出长度="
              f"{[len(r['generated_token_ids']) for r in warmup['requests']]}", flush=True)
        for repeat in range(1, 6):
            row = generate(prompt_ids, batch_size)
            row.update(phase="formal", repeat=repeat,
                       matches_first_warmup=all(r["generated_token_ids"] == reference_ids
                                               for r in row["requests"]))
            rows.append(row)
            save(args.output / "samples.json", rows)
            print(f"batch={batch_size} | 正式{repeat} | 整批={row['wall_seconds']*1000:.2f} ms"
                  f" | 输出={row['output_tokens']} token"
                  f" | 端到端输出吞吐={row['output_tokens']/row['wall_seconds']:.2f} tok/s"
                  f" | 与预热一致={row['matches_first_warmup']}", flush=True)
    summary = {str(bs): summarize([row for row in rows
                                  if row["phase"] == "formal" and row["batch_size"] == bs])
               for bs in (1, 4)}
    save(args.output / "summary.json", summary)
    gpu_snapshot(args.output / "nvidia_smi_after.txt")


def orchestrate(args):
    shutil.copy2(Path(__file__).resolve(), args.output / Path(__file__).name)
    order = ["source_fp16", "awq_eager", "awq_eager", "source_fp16"]
    manifest = {"order": order, "timing_scope": __doc__, "runs": []}
    save(args.output / "manifest.json", manifest)
    for index, config in enumerate(order):
        pass_number = 1 if index < 2 else 2
        name = f"{index+1:02d}_{config}"
        output = args.output / name
        command = [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--config", config, "--pass-number", str(pass_number),
                   "--hf-dir", str(args.hf_dir), "--awq-dir", str(args.awq_dir),
                   "--output", str(output)]
        print(f"\n=== {index+1}/{len(order)}：{config}，第{pass_number}轮 ===", flush=True)
        with (args.output / f"{name}_console.log").open("w") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            status = process.wait()
        manifest["runs"].append({"name": name, "config": config,
                                 "pass_number": pass_number, "returncode": status})
        save(args.output / "manifest.json", manifest)
        if status:
            raise RuntimeError(f"{name} failed; preserve this result directory")

    combined = {}
    token_sets = {}
    for config in dict.fromkeys(order):
        formal = []
        for run in manifest["runs"]:
            if run["config"] == config:
                formal += [row for row in json.loads((args.output / run["name"] / "samples.json").read_text())
                           if row["phase"] == "formal"]
        combined[config] = {str(bs): summarize([row for row in formal if row["batch_size"] == bs])
                            for bs in (1, 4)}
        token_sets[config] = {tuple(r["generated_token_ids"]) for row in formal for r in row["requests"]}
    reference = token_sets["awq_eager"]
    agreement = {config: token_sets[config] == reference and len(reference) == 1
                 for config in combined}
    save(args.output / "comparison.json", {
        "scope": __doc__, "configurations": combined,
        "all_formal_token_ids_match_awq_eager": agreement,
        "note": "Different output lengths must be considered when comparing source FP16 and AWQ."
    })
    print("\n正式汇总（每配置两次独立加载，每批大小共10次正式测量）：", flush=True)
    for config, batches in combined.items():
        for bs, row in batches.items():
            print(f"{config:13s} batch={bs} | 整批={row['wall_ms_mean']:.2f}"
                  f" ± {row['wall_ms_sample_std']:.2f} ms"
                  f" | 端到端输出吞吐={row['output_tokens_per_second']:.2f} tok/s"
                  f" | 单请求输出长度={row['output_lengths_per_request']}", flush=True)
    print("正式输出token均与AWQ Eager一致：", agreement, flush=True)
    print("结果目录：", args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dir", type=Path, default=Path("/root/rivermind-data/models/qwen-hf"))
    parser.add_argument("--awq-dir", type=Path, default=Path("/root/rivermind-data/models/qwen-awq-tiedfix"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", choices=list(CONFIGS), help="Run only one explicit configuration instead of the FP16/AWQ comparison")
    parser.add_argument("--pass-number", type=int, choices=(1, 2), default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.hf_dir = args.hf_dir.resolve(strict=True)
    args.awq_dir = args.awq_dir.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        worker(args) if args.config else orchestrate(args)
    except BaseException:
        (args.output / "error.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
