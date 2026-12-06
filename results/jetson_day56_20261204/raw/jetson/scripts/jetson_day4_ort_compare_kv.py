import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from jetson_day4_ort_generate import make_prompt

root = Path.home() / "qwen-jetson"
model_dir = root / "models/qwen-ort-cuda"
output_dir = Path(sys.argv[1])

config = json.loads((model_dir / "genai_config.json").read_text())
model = config["model"]
decoder = model["decoder"]
tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

question = "1+1等于几？只回答数字。"
prompt = make_prompt(model_dir, question)
prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids

eos = model["eos_token_id"]
eos = set(eos if isinstance(eos, list) else [eos])

empty_kv = {
    f"past_key_values.{layer}.{kind}": np.empty(
        (1, decoder["num_key_value_heads"], 0, decoder["head_size"]),
        dtype=np.float16,
    )
    for layer in range(decoder["num_hidden_layers"])
    for kind in ("key", "value")
}

options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
options.enable_cpu_mem_arena = False
options.enable_mem_pattern = False

print("开始加载模型……", flush=True)
session = ort.InferenceSession(
    str(model_dir / decoder["filename"]),
    sess_options=options,
    providers=[
        ("CUDAExecutionProvider", {
            "device_id": 0,
            "arena_extend_strategy": "kSameAsRequested",
        }),
        "CPUExecutionProvider",
    ],
)
session.disable_fallback()
if "CUDAExecutionProvider" not in session.get_providers():
    raise RuntimeError("会话没有启用 CUDA。")

output_names = [item.name for item in session.get_outputs()]


def cached_forward(ids, past, total_length):
    binding = session.io_binding()
    input_ids = np.asarray([ids], dtype=np.int64)
    mask = np.ones((1, total_length), dtype=np.int64)

    binding.bind_cpu_input("input_ids", input_ids)
    binding.bind_cpu_input("attention_mask", mask)

    for name, empty in empty_kv.items():
        if past is None:
            binding.bind_cpu_input(name, empty)
        else:
            present_name = name.replace("past_key_values.", "present.")
            binding.bind_ortvalue_input(name, past[present_name])

    for name in output_names:
        binding.bind_output(name, "cuda", 0)

    session.run_with_iobinding(binding)
    binding.synchronize_outputs()

    outputs = dict(zip(output_names, binding.get_outputs()))
    logits = outputs.pop("logits").numpy()[0, -1].astype(np.float32)
    return logits, outputs


def full_forward(ids):
    feed = dict(empty_kv)
    feed["input_ids"] = np.asarray([ids], dtype=np.int64)
    feed["attention_mask"] = np.ones((1, len(ids)), dtype=np.int64)

    # 使用普通 run 接口，不复用历史 KV，只取 logits。
    result = session.run(["logits"], feed)[0]
    return result[0, -1].astype(np.float32)


generated = []
records = []
past = None
current_ids = prompt_ids

print("问题：", question, flush=True)
print("输入 token 数：", len(prompt_ids), flush=True)

for index in range(16):
    full_ids = prompt_ids + generated

    cached_logits, past = cached_forward(
        current_ids, past, len(full_ids)
    )
    full_logits = full_forward(full_ids)

    if not (
        np.isfinite(cached_logits).all()
        and np.isfinite(full_logits).all()
    ):
        raise RuntimeError("logits 出现 NaN 或 Inf。")

    cached_token = int(np.argmax(cached_logits))
    full_token = int(np.argmax(full_logits))
    difference = np.abs(cached_logits - full_logits)

    record = {
        "step": index + 1,
        "cached_token": cached_token,
        "full_token": full_token,
        "same_top1": cached_token == full_token,
        "max_abs_diff": float(difference.max()),
        "mean_abs_diff": float(difference.mean()),
    }
    records.append(record)

    cached_text = tokenizer.decode(
        [cached_token], skip_special_tokens=False
    )
    full_text = tokenizer.decode(
        [full_token], skip_special_tokens=False
    )

    print(
        f"第 {index + 1:02d} 步 | "
        f"KV={cached_token} {cached_text!r} | "
        f"重算={full_token} {full_text!r} | "
        f"一致={record['same_top1']} | "
        f"最大差={record['max_abs_diff']:.6f} | "
        f"平均差={record['mean_abs_diff']:.6f}",
        flush=True,
    )

    # 统一采用重算路径选出的 token，保证下一步前缀相同。
    generated.append(full_token)
    current_ids = [full_token]
    if full_token in eos:
        break

answer = tokenizer.decode(generated, skip_special_tokens=True)
matched = sum(row["same_top1"] for row in records)

summary = {
    "question": question,
    "prompt": prompt,
    "records": records,
    "matching_steps": matched,
    "total_steps": len(records),
    "full_recompute_answer": answer,
    "generated_token_ids": generated,
}
(output_dir / "comparison.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(f"\n下一 token 一致：{matched}/{len(records)}", flush=True)
print("完整前缀重算的回答：", answer, flush=True)
print("结果目录：", output_dir, flush=True)
