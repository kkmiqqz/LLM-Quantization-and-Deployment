"""Repeated in-process ORT CUDA generation; one session, fresh KV per request."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

sys.path.insert(0, str(Path.home() / "qwen-jetson/scripts"))
from jetson_day4_ort_generate import make_prompt


import math

def read_vmstat():
    values = dict(line.split() for line in Path('/proc/vmstat').read_text().splitlines())
    return {key: int(values[key]) for key in ('pswpin', 'pswpout', 'pgmajfault', 'oom_kill') if key in values}


def make_exact_prompt(tokenizer, model_dir, target):
    prefix = '以下是背景记录，仅用于提供上下文，不要复述背景。\n'
    line = '记录：设备在本地执行模型推理，并记录请求时延和内存占用。\n'
    suffix = '\n请用两句话解释什么是模型量化。'

    def encode(filler):
        question = prefix + filler + suffix
        prompt = make_prompt(model_dir, question)
        return question, prompt, tokenizer.encode(prompt, add_special_tokens=False).ids

    filler = ''
    if len(encode(filler)[2]) > target:
        raise ValueError('Target is too short for the complete chat template')
    for _ in range(target):
        candidate = filler + line
        if len(encode(candidate)[2]) > target - 8:
            break
        filler = candidate
    else:
        raise ValueError('Background construction did not converge')
    # Small text padding adjusts the full rendered prompt. No chat delimiters,
    # question tokens or assistant-start tokens are sliced away.
    for unit in (' x', ' a', ' 0', '\n'):
        for count in range(97):
            question, prompt, ids = encode(filler + unit * count)
            if len(ids) == target:
                return question, prompt, ids
    raise ValueError(f'Cannot construct exactly {target} tokens with this tokenizer')


def stats(values):
    values = [value for value in values if value is not None]
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else None,
        "stdev": statistics.stdev(values) if len(values) > 1 else None,
        "median": statistics.median(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path.home() / "qwen-jetson/models/qwen-ort-cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--question", default="请用两句话解释什么是模型量化。")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--target-tokens", type=int, required=True)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 2 or args.threads < 1:
        raise ValueError("Require >=1 warmup, >=2 formal repeats, and >=1 thread")
    if not 1 <= args.max_new_tokens <= 128:
        raise ValueError("max-new-tokens must be between 1 and 128")
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((args.model_dir / "genai_config.json").read_text())
    model_cfg, decoder = cfg["model"], cfg["model"]["decoder"]
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    args.question, prompt, prompt_ids = make_exact_prompt(tokenizer, args.model_dir, args.target_tokens)
    if not prompt_ids or len(prompt_ids) + args.max_new_tokens > 1200:
        raise ValueError("Input plus output limit must not exceed 1200 tokens")
    if any(not 0 <= token < model_cfg["vocab_size"] for token in prompt_ids):
        raise ValueError("Input token exceeds model vocabulary")
    eos_ids = model_cfg["eos_token_id"]
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])

    # Inherit the export's CUDA settings, then preserve the validated allocation policy.
    cuda_options = {}
    for entry in decoder.get("session_options", {}).get("provider_options", []):
        cuda_options.update(entry.get("cuda", {}))
    cuda_options.update({"device_id": "0", "arena_extend_strategy": "kSameAsRequested"})
    if str(cuda_options.get("enable_skip_layer_norm_strict_mode")).lower() not in {"1", "true"}:
        raise RuntimeError("Export config does not enable strict mode; stop before loading")
    if str(cuda_options.get("enable_cuda_graph", "0")).lower() not in {"0", "false"}:
        raise RuntimeError("This baseline requires CUDA Graph off")

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.enable_profiling = False

    print("ORT：", ort.__version__, flush=True)
    print("问题：", args.question, flush=True)
    print("输入 token 数：", len(prompt_ids), flush=True)
    print("加载模型一次；各轮均从空历史 KV 开始。", flush=True)
    load_start = time.perf_counter_ns()
    session = ort.InferenceSession(
        str(args.model_dir / decoder["filename"]), sess_options=options,
        providers=[("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"],
    )
    session.disable_fallback()
    load_seconds = (time.perf_counter_ns() - load_start) / 1e9
    actual_cuda = session.get_provider_options().get("CUDAExecutionProvider", {})
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("CUDA provider is not active")
    if str(actual_cuda.get("enable_skip_layer_norm_strict_mode")).lower() not in {"1", "true"}:
        raise RuntimeError("Strict mode is not active")
    print("实际 strict_mode：", actual_cuda.get("enable_skip_layer_norm_strict_mode"), flush=True)
    print(f"模型加载：{load_seconds:.3f} s（不计入生成计时）", flush=True)
    actual_options = session.get_session_options()
    if actual_options.intra_op_num_threads != 4 or actual_options.get_session_config_entry("session.intra_op.allow_spinning") != "0":
        raise RuntimeError("Unexpected CPU thread settings")
    output_names = [item.name for item in session.get_outputs()]
    if any(item.type != "tensor(float16)" for item in session.get_outputs() if item.name != "logits"):
        raise RuntimeError("Expected FP16 KV outputs")
    layers, heads, width = (
        decoder["num_hidden_layers"], decoder["num_key_value_heads"], decoder["head_size"]
    )
    empty_kv = {
        f"past_key_values.{layer}.{kind}": np.empty((1, heads, 0, width), dtype=np.float16)
        for layer in range(layers) for kind in ("key", "value")
    }

    def step(ids, past, length):
        binding = session.io_binding()
        input_ids = np.asarray([ids], dtype=np.int64)
        total_length = length + len(ids)
        mask = np.ones((1, total_length), dtype=np.int64)
        binding.bind_cpu_input("input_ids", input_ids)
        binding.bind_cpu_input("attention_mask", mask)
        for name, empty in empty_kv.items():
            if past is None:
                binding.bind_cpu_input(name, empty)
            else:
                binding.bind_ortvalue_input(name, past[name.replace("past_key_values.", "present.")])
        for name in output_names:
            binding.bind_output(name, "cuda", 0)
        session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        outputs = dict(zip(output_names, binding.get_outputs()))
        logits = outputs.pop("logits").numpy()
        if list(logits.shape) != [1, len(ids), model_cfg["vocab_size"]]:
            raise RuntimeError(f"Unexpected logits shape: {logits.shape}")
        if not np.isfinite(logits[0, -1]).all():
            raise RuntimeError("Non-finite next-token logits")
        expected = [1, heads, total_length, width]
        for value in outputs.values():
            if list(value.shape()) != expected or value.device_name().lower() != "cuda":
                raise RuntimeError("Unexpected KV shape or device")
        token = int(np.argmax(logits[0, -1]))
        return token, outputs, total_length

    def measure(index, warmup):
        # No history is carried between requests; allocator buffers may still be reused.
        past, length, ids = None, 0, prompt_ids
        generated, steps = [], []
        first_ns = None
        finish_reason = "length"
        vmstat_before = read_vmstat()
        start_unix = time.time()
        start_ns = time.perf_counter_ns()
        for position in range(args.max_new_tokens):
            step_start = time.perf_counter_ns()
            token, past, length = step(ids, past, length)
            selected_ns = time.perf_counter_ns()
            if first_ns is None:
                first_ns = selected_ns
            generated.append(token)
            steps.append({
                "index": position + 1, "token_id": token, "kv_length": length,
                "step_ms": (selected_ns - step_start) / 1e6,
                "token_selected_elapsed_ms": (selected_ns - start_ns) / 1e6,
            })
            if token in eos_ids:
                finish_reason = "eos"
                break
            ids = [token]
        # Stop at the selection of the final token, before text decoding and file writes.
        end_ns = selected_ns
        vmstat_after = read_vmstat()
        logical_kv_bytes = sum(math.prod(value.shape()) * 2 for value in past.values())
        total_ms = (end_ns - start_ns) / 1e6
        decode_ms = (end_ns - first_ns) / 1e6
        decode_steps = len(generated) - 1
        result = {
            "index": index, "warmup": warmup,
            "vmstat_before": vmstat_before, "vmstat_after": vmstat_after,
            "vmstat_delta": {key: vmstat_after[key] - value for key, value in vmstat_before.items()},
            "logical_kv_final_bytes": logical_kv_bytes,
            "logical_kv_prefill_bytes": layers * 2 * heads * width * len(prompt_ids) * 2,
            "final_kv_length": length,
            "start_unix_s": start_unix, "prompt_tokens": len(prompt_ids),
            "output_tokens_including_eos": len(generated), "decode_steps": decode_steps,
            "first_token_ms": (first_ns - start_ns) / 1e6,
            "generation_ms": total_ms, "decode_window_ms": decode_ms,
            "decode_tps": decode_steps * 1000 / decode_ms if decode_steps and decode_ms else None,
            "finish_reason": finish_reason, "generated_token_ids": generated,
            "answer": tokenizer.decode(generated, skip_special_tokens=True), "steps": steps,
        }
        return result

    metadata = {
        "ort_version": ort.__version__, "ort_build": ort.get_build_info(),
        "model_dir": str(args.model_dir), "question": args.question,
        "prompt": prompt, "prompt_token_ids": prompt_ids,
        "warmup_count": args.warmup, "formal_count": args.repeats,
        "max_new_tokens": args.max_new_tokens, "threads": args.threads,
        "target_prompt_tokens": args.target_tokens, "intra_op_allow_spinning": "0",
        "prompt_construction": "Repeated background records plus short text padding; actual complete chat-template token count is exact",
        "providers": session.get_providers(), "cuda_options_requested": cuda_options,
        "cuda_options_actual": actual_cuda, "load_seconds": load_seconds,
        "graph_optimization": "ORT_ENABLE_ALL", "cpu_mem_arena": False,
        "memory_pattern": False, "profiling": False, "sampling": "greedy",
        "fresh_kv_each_request": True,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "timing_definition": {
            "first_token_ms": "Pre-tokenized request start to first token selected in Python; excludes model load and HTTP",
            "generation_ms": "Same start to final token selected; excludes text decoding and result-file writes",
            "decode_tps": "(output token count including EOS - 1) / time from first to last token selection",
            "includes": "Input construction/binding, ORT execution, synchronization, logits copy, validation and greedy token selection",
        },
    }
    (args.output / "run_info.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    records = []
    baseline_tokens = None
    for index in range(args.warmup + args.repeats):
        warmup = index < args.warmup
        result = measure(index, warmup)
        if baseline_tokens is None:
            baseline_tokens = result["generated_token_ids"]
        result["same_tokens_as_first_warmup"] = result["generated_token_ids"] == baseline_tokens
        records.append(result)
        filename = f"request_{index:02d}.json"
        (args.output / filename).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        label = f"预热 {index + 1}" if warmup else f"正式 {index - args.warmup + 1}"
        rate = f"{result['decode_tps']:.2f}" if result["decode_tps"] is not None else "NA"
        print(
            f"{label}: 首 token={result['first_token_ms']:.2f} ms | "
            f"生成总耗时={result['generation_ms']/1000:.3f} s | "
            f"输出含EOS={result['output_tokens_including_eos']} | "
            f"Decode={rate} tok/s | 与预热输出一致={result['same_tokens_as_first_warmup']}",
            flush=True,
        )
        if not result["answer"].strip() or result["answer"] == args.question:
            print("注意：回答为空或完整复述问题，请检查已保存结果。", flush=True)
    formal = [row for row in records if not row["warmup"]]
    summary = {
        "formal_count": len(formal),
        "metrics": {key: stats(row[key] for row in formal) for key in ("first_token_ms", "generation_ms", "decode_tps")},
        "output_token_counts_including_eos": sorted({row["output_tokens_including_eos"] for row in formal}),
        "all_formal_tokens_equal": all(row["generated_token_ids"] == formal[0]["generated_token_ids"] for row in formal),
        "all_formal_match_warmup": all(row["same_tokens_as_first_warmup"] for row in formal),
        "finish_reasons": sorted({row["finish_reason"] for row in formal}),
        "last_answer": formal[-1]["answer"],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n正式测量汇总（排除预热）：", flush=True)
    for key, label, unit in (("first_token_ms", "首 token 延迟", "ms"), ("generation_ms", "整段生成耗时", "ms"), ("decode_tps", "Decode 速度", "tok/s")):
        value = summary["metrics"][key]
        if value["mean"] is not None and value["stdev"] is not None:
            print(f"{label}：{value['mean']:.2f} ± {value['stdev']:.2f} {unit}；中位数 {value['median']:.2f}", flush=True)
        else:
            print(f"{label}：NA", flush=True)
    print("正式输出 token 数（含 EOS）：", summary["output_token_counts_including_eos"], flush=True)
    print("全部正式输出一致：", summary["all_formal_tokens_equal"], flush=True)
    print("最后一次回答：", summary["last_answer"], flush=True)
    print("结果目录：", args.output, flush=True)


if __name__ == "__main__":
    main()
