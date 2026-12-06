"""Compare first-step vLLM scores: source BF16, source FP16 and AWQ FP16.

One prompt, one output token per fresh worker. Eager mode; no package changes.
The observation callback returns logits unchanged, including any NaN/Inf.
This is a numerical diagnostic, not a performance benchmark.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

CASES = ("source_bf16", "source_fp16", "awq_fp16")
QUESTION = "1+1等于几？只回答数字。"


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class CaptureFirstLogits:
    def __init__(self, folder):
        self.folder = str(folder)

    def __call__(self, generated_ids, logits):
        import torch
        scores = logits.detach().to(device="cpu", dtype=torch.float32).flatten()
        finite = torch.isfinite(scores)
        record = {"generated_prefix_ids": list(generated_ids), "score_count": scores.numel(),
                  "nan": int(torch.isnan(scores).sum().item()),
                  "positive_inf": int(torch.isposinf(scores).sum().item()),
                  "negative_inf": int(torch.isneginf(scores).sum().item()),
                  "finite": int(finite.sum().item()),
                  "all_finite": bool(finite.all().item()),
                  "note": "Observed at the custom logits-processor boundary; negative infinity may be intentional masking. Scores are returned unchanged."}
        if finite.any():
            indices = torch.nonzero(finite, as_tuple=True)[0]
            values = scores[finite]
            top_values, top_positions = torch.topk(values, min(5, values.numel()))
            record["finite_min"] = float(values.min().item())
            record["finite_max"] = float(values.max().item())
            record["top_finite"] = [{"id": int(indices[pos].item()), "score": float(value.item())}
                                    for pos, value in zip(top_positions, top_values)]
        else:
            record["top_finite"] = []
        save(Path(self.folder) / "first_logits.json", record)
        print("首步logits：", json.dumps(record, ensure_ascii=False), flush=True)
        return logits


def worker(args):
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    args.output.mkdir(parents=True, exist_ok=False)
    if not vllm.__version__.startswith("0.5.4"):
        raise RuntimeError(f"This probe targets vLLM 0.5.4; found {vllm.__version__}")
    if "logits_processors" not in inspect.signature(SamplingParams).parameters:
        raise RuntimeError("This SamplingParams does not expose the expected logits_processors interface")
    # Save installed interfaces instead of assuming a newer vLLM implementation.
    for label, obj in (("sampling_params", SamplingParams), ("llm", LLM)):
        source = inspect.getsourcefile(obj)
        if source:
            shutil.copy2(source, args.output / f"installed_{label}.py")
    tokenizer = AutoTokenizer.from_pretrained(str(args.hf_dir), local_files_only=True)
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": QUESTION}],
                                           tokenize=False, add_generation_prompt=True)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    awq = args.case == "awq_fp16"
    model_dir = args.awq_dir if awq else args.hf_dir
    dtype = "bfloat16" if args.case == "source_bf16" else "half"
    quant = "awq" if awq else None
    save(args.output / "run_info.json", {"case": args.case, "model": str(model_dir.resolve()),
         "torch": torch.__version__, "vllm": vllm.__version__, "python": sys.version,
         "executable": sys.executable, "dtype_requested": dtype, "quantization_requested": quant,
         "enforce_eager": True, "question": QUESTION, "prompt": prompt, "prompt_token_ids": ids,
         "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "scope": "First next-token scores, no model correction and no performance claim"})
    print(f"开始 {args.case} | dtype={dtype} | quantization={quant} | 输入={len(ids)}", flush=True)
    llm = LLM(model=str(model_dir), dtype=dtype, quantization=quant, enforce_eager=True,
              max_model_len=512, max_num_seqs=1, gpu_memory_utilization=0.4,
              enable_prefix_caching=False, seed=42)
    callback = CaptureFirstLogits(args.output)
    params = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=False,
                            logits_processors=[callback])
    result = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
    if list(result.prompt_token_ids) != ids:
        raise RuntimeError("Actual input IDs differ from the fixed prompt")
    item = result.outputs[0]
    score_file = args.output / "first_logits.json"
    if not score_file.is_file():
        raise RuntimeError("The callback did not write a logits observation")
    record = json.loads(score_file.read_text())
    for entry in record.get("top_finite", []):
        try:
            entry["text"] = tokenizer.decode([entry["id"]])
        except Exception:
            entry["text"] = "<not decodable by this tokenizer>"
    save(score_file, record)
    summary = {"case": args.case, "generated_token_ids": list(item.token_ids), "answer": item.text,
               "finish_reason": item.finish_reason, "first_logits": record,
               "expected_first_id": 17, "expected_first_text": "2"}
    save(args.output / "summary.json", summary)
    print(f"结果：{args.case} | token={list(item.token_ids)} | 文本={item.text!r} | NaN={record['nan']} +Inf={record['positive_inf']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-dir", type=Path, default=Path("/root/rivermind-data/models/qwen-hf"))
    p.add_argument("--awq-dir", type=Path, default=Path("/root/rivermind-data/models/qwen-awq"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.case:
        try:
            worker(args)
        except Exception:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "error.txt").write_text(traceback.format_exc())
            raise
        return
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    args.output.mkdir(parents=True)
    shutil.copy2(__file__, args.output / Path(__file__).name)
    rows = []
    for case in CASES:
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--case", case,
                   "--hf-dir", str(args.hf_dir), "--awq-dir", str(args.awq_dir),
                   "--output", str(args.output / case)]
        with (args.output / f"{case}_console.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace", bufsize=1)
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            code = process.wait()
        row = {"case": case, "exit_code": code}
        result_path = args.output / case / "summary.json"
        if result_path.is_file():
            row["summary"] = json.loads(result_path.read_text())
        rows.append(row)
    save(args.output / "comparison.json", rows)
    print("\n首步对照汇总：", flush=True)
    for row in rows:
        summary = row.get("summary")
        if summary:
            scores = summary["first_logits"]
            print(f"{row['case']}: NaN={scores['nan']} +Inf={scores['positive_inf']} -Inf={scores['negative_inf']} | token={summary['generated_token_ids']} | {summary['answer']!r}", flush=True)
        else:
            print(f"{row['case']}: 执行异常，exit={row['exit_code']}，查看对应console/error文件", flush=True)
    print("结果目录：", args.output, flush=True)
    if any(row["exit_code"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
