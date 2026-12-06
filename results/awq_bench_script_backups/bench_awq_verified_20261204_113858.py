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