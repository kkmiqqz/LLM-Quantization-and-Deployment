"""Functional check of an existing AWQ model; no installation or requantization.

Each invocation uses one fresh vLLM process. This is a correctness smoke test,
not a throughput or TTFT benchmark. Preserve the full console alongside JSON.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

CASES = [
    ("math_add", "1+1等于几？只回答数字。", "2"),
    ("math_multiply", "7乘8等于几？只回答数字。", "56"),
    ("math_subtract", "Answer with only the numeral: 12 minus 5.", "7"),
    ("extract_device", "文本：设备编号为 JETSON-07，功耗模式为20W。只输出设备编号。", "JETSON-07"),
    ("explain_quantization", "请用两句话解释什么是模型量化。", None),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("/root/rivermind-data/models/qwen-awq"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("eager", "graph"), required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    args.output.mkdir(parents=True)
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    info = {"python": sys.version, "executable": sys.executable, "architecture": platform.machine(),
            "torch": torch.__version__, "vllm": vllm.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "model": str(args.model_dir.resolve()), "mode": args.mode,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model_config": json.loads((args.model_dir / "config.json").read_text()),
            "scope": "new functional observation, not validation of historical throughput"}
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    info["gpu"] = torch.cuda.get_device_name(0)
    (args.output / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    llm = LLM(model=str(args.model_dir), quantization="awq_marlin", dtype="half",
              max_model_len=512, gpu_memory_utilization=0.4, max_num_seqs=4,
              enable_prefix_caching=False, enforce_eager=args.mode == "eager", seed=42)
    sampling = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=False)
    rows = []
    for case_id, question, expected in CASES:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": question}],
                                               tokenize=False, add_generation_prompt=True)
        result = llm.generate([prompt], sampling, use_tqdm=False)[0]
        output = result.outputs[0]
        ids = list(output.token_ids)
        row = {"id": case_id, "question": question, "prompt": prompt,
               "prompt_token_ids": list(result.prompt_token_ids),
               "generated_token_ids": ids, "answer": output.text,
               "finish_reason": output.finish_reason, "expected": expected,
               "exact_check": output.text.strip() == expected if expected is not None else None,
               "all_tokens_zero": bool(ids) and all(token == 0 for token in ids)}
        rows.append(row)
        (args.output / f"{case_id}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2))
        print(f"{case_id} | output_tokens={len(ids)} | check={row['exact_check']} | zero_only={row['all_tokens_zero']}", flush=True)
        print("回答：", output.text, flush=True)
    summary = {"cases": rows, "automatic_passes": sum(r["exact_check"] is True for r in rows),
               "automatic_cases": sum(r["expected"] is not None for r in rows),
               "manual_cases": sum(r["expected"] is None for r in rows),
               "note": "Exact format failures are distinct from repeated token-zero degeneration; review raw answers."}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("结果目录：", args.output, flush=True)


if __name__ == "__main__":
    main()
