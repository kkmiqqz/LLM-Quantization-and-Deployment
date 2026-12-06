"""Compare repeated AWQ outputs and scores at an observed divergence.

Read-only diagnostic for the recorded vLLM 0.5.4 environment. No performance
measurements. Natural outputs retain the 64-token limit; instrumented outputs
intentionally stop after the divergence token. Scores are returned unchanged.
CPU score observation can itself change execution timing.
"""
import argparse
import hashlib
import json
import shutil
import sys
import traceback
from pathlib import Path


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


class Observe:
    def __init__(self, target_prefix):
        self.target_prefix = list(target_prefix)
        self.records = []
        self.arrays = {}

    def __call__(self, generated_ids, logits):
        import numpy as np
        import torch
        prefix = list(generated_ids)
        if len(prefix) not in (0, len(self.target_prefix)):
            return logits
        values = logits.detach().to(device="cpu", dtype=torch.float32).flatten().numpy().copy()
        step = len(prefix) + 1
        finite = np.isfinite(values)
        finite_ids = np.flatnonzero(finite)
        top = finite_ids[np.argsort(values[finite_ids])[-10:][::-1]]
        record = {"step": step, "generated_prefix_ids": prefix,
                  "matches_observed_divergence_prefix": prefix == self.target_prefix,
                  "nan": int(np.isnan(values).sum()),
                  "positive_inf": int(np.isposinf(values).sum()),
                  "negative_inf": int(np.isneginf(values).sum()),
                  "all_finite": bool(finite.all()),
                  "top_finite": [{"id": int(i), "score": float(values[i])} for i in top],
                  "top_two_gap": float(values[top[0]] - values[top[1]]) if len(top) > 1 else None}
        self.records.append(record)
        self.arrays[f"step_{step}"] = values
        return logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("/root/rivermind-data/models/qwen-awq-tiedfix"))
    parser.add_argument("--hf-dir", type=Path, default=Path("/root/rivermind-data/models/qwen-hf"))
    parser.add_argument("--kernel", choices=("awq", "awq_marlin"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except BaseException:
        (args.output / "error.txt").write_text(traceback.format_exc())
        raise


def run(args):
    import numpy as np
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    if vllm.__version__ != "0.5.4":
        raise RuntimeError("This probe targets the recorded vLLM 0.5.4 environment")
    reference = json.loads((args.reference_dir / "run_info.json").read_text())
    ids = reference["prompt_token_ids"]
    sequences = []
    for path in sorted(args.reference_dir.glob("raw_generation_*.json")):
        record = json.loads(path.read_text())
        if record["expected_prompt_token_ids"] == ids:
            sequences += [r["generated_token_ids"] for r in record["requests"]]
    if len(sequences) < 2:
        raise ValueError("Reference needs at least two repeated outputs")
    common = 0
    while common < min(map(len, sequences)) and len({seq[common] for seq in sequences}) == 1:
        common += 1
    if common == min(map(len, sequences)):
        raise ValueError("Reference has no token divergence to investigate")
    prefix = sequences[0][:common]
    target_step = common + 1
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    hf_tokenizer = AutoTokenizer.from_pretrained(str(args.hf_dir), local_files_only=True)
    config = json.loads((args.model_dir / "config.json").read_text())
    info = {"kernel": args.kernel, "python": sys.version, "torch": torch.__version__,
            "vllm": vllm.__version__, "model": str(args.model_dir.resolve()),
            "reference_dir": str(args.reference_dir.resolve()), "model_config": config,
            "prompt_token_ids": ids, "observed_common_prefix": prefix,
            "target_step": target_step, "temperature": 0, "seed": 42,
            "max_model_len": 512, "max_num_seqs": 4, "gpu_memory_utilization": 0.4,
            "enforce_eager": True, "enable_prefix_caching": False,
            "natural_repeats": 5, "instrumented_repeats": 5,
            "scope": __doc__, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save(args.output / "run_info.json", info)
    shutil.copy2(Path(__file__).resolve(), args.output / Path(__file__).name)
    package = Path(vllm.__file__).parent
    for relative in ("model_executor/layers/quantization/awq_marlin.py",
                     "model_executor/layers/quantization/utils/marlin_utils.py"):
        source = package / relative
        if source.is_file():
            shutil.copy2(source, args.output / ("installed_" + source.name))
    llm = LLM(model=str(args.model_dir), tokenizer=str(args.model_dir), dtype="half",
              quantization=args.kernel, enforce_eager=True, max_model_len=512,
              max_num_seqs=4, gpu_memory_utilization=0.4, enable_prefix_caching=False,
              tensor_parallel_size=1, trust_remote_code=False, seed=42)

    def generate(input_ids, params):
        result = llm.generate([{"prompt_token_ids": list(input_ids)}], params, use_tqdm=False)[0]
        item = result.outputs[0]
        return {"prompt_token_ids": list(result.prompt_token_ids),
                "generated_token_ids": list(item.token_ids), "text": item.text,
                "text_with_special_tokens": tokenizer.decode(item.token_ids, skip_special_tokens=False),
                "finish_reason": item.finish_reason, "stop_reason": getattr(item, "stop_reason", None)}

    natural = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=False)
    gates = []
    for question, expected in (("1+1等于几？只回答数字。", "2"),
                               ("7乘8等于几？只回答数字。", "56"),
                               ("Answer with only the numeral: 12 minus 5.", "7")):
        gate_ids = hf_tokenizer.apply_chat_template([{"role":"user", "content":question}],
                                                     tokenize=True, add_generation_prompt=True)
        row = generate(gate_ids, natural)
        row.update(question=question, expected=expected, passed=row["text"].strip() == expected)
        gates.append(row)
        save(args.output / "gates.json", gates)
        if not row["passed"]:
            raise RuntimeError("Arithmetic gate failed; raw gate output was preserved")

    rows = []
    for repeat in range(1, 6):
        row = generate(ids, natural)
        row.update(repeat=repeat, phase="natural")
        rows.append(row)
        save(args.output / "natural_outputs.json", rows)
        print(f"{args.kernel} 自然生成{repeat} | 长度={len(row['generated_token_ids'])}"
              f" | 结束={row['finish_reason']} | 回答={row['text']!r}", flush=True)

    observations = []
    reference_scores = {}
    for repeat in range(1, 6):
        observer = Observe(prefix)
        params = SamplingParams(temperature=0.0, max_tokens=target_step, ignore_eos=False,
                                logits_processors=[observer])
        row = generate(ids, params)
        row.update(repeat=repeat, phase="instrumented", scores=observer.records)
        np.savez_compressed(args.output / f"scores_{repeat:02d}.npz", **observer.arrays)
        for record in observer.records:
            record["top_finite"] = [{**entry, "text": tokenizer.decode([entry["id"]])}
                                     for entry in record["top_finite"]]
            key = tuple(record["generated_prefix_ids"])
            values = observer.arrays[f"step_{record['step']}"]
            if record["all_finite"]:
                baseline = reference_scores.setdefault(key, values)
                record["max_abs_difference_same_prefix"] = float(np.max(np.abs(values - baseline)))
            if record["step"] == target_step:
                print(f"{args.kernel} 分数观察{repeat} | 第{target_step}步"
                      f" | 前缀一致={record['matches_observed_divergence_prefix']}"
                      f" | NaN={record['nan']} +Inf={record['positive_inf']}"
                      f" | Top2差={record['top_two_gap']}"
                      f" | Top3={record['top_finite'][:3]}"
                      f" | 同前缀最大分数差={record.get('max_abs_difference_same_prefix')}", flush=True)
        observations.append(row)
        save(args.output / "observed_outputs.json", observations)
    save(args.output / "summary.json", {
        "kernel": args.kernel, "target_step": target_step,
        "natural_output_lengths": [len(row["generated_token_ids"]) for row in rows],
        "natural_finish_reasons": [row["finish_reason"] for row in rows],
        "natural_unique_token_sequences": len({tuple(row["generated_token_ids"]) for row in rows}),
        "observations": [record for row in observations for record in row["scores"]],
        "note": "Instrumented length stops are intentional; no throughput or quality pass is claimed."
    })
    print("自然生成不同token序列数：", len({tuple(row["generated_token_ids"]) for row in rows}), flush=True)
    print("结果目录：", args.output, flush=True)


if __name__ == "__main__":
    main()
