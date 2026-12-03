import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

model_dir = Path(sys.argv[1])
run_dir = Path(sys.argv[2])
run_dir.mkdir(parents=True, exist_ok=True)

config = json.loads((model_dir / "genai_config.json").read_text())
decoder = config["model"]["decoder"]
layers = decoder["num_hidden_layers"]
kv_heads = decoder["num_key_value_heads"]
head_size = decoder["head_size"]
vocab_size = config["model"]["vocab_size"]

options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1

# 导出图已经包含融合算子；本轮先减少额外优化与内存预分配。
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
options.enable_cpu_mem_arena = False
options.enable_mem_pattern = False
options.enable_profiling = True
options.profile_file_prefix = str(run_dir / "ort_profile")

print("ORT：", ort.__version__, flush=True)
print("开始加载 FP16 模型……", flush=True)
load_start = time.perf_counter()

session = ort.InferenceSession(
    str(model_dir / decoder["filename"]),
    sess_options=options,
    providers=[
        (
            "CUDAExecutionProvider",
            {
                "device_id": 0,
                "arena_extend_strategy": "kSameAsRequested",
            },
        ),
        "CPUExecutionProvider",
    ],
)
session.disable_fallback()

load_seconds = time.perf_counter() - load_start
providers = session.get_providers()
print("会话后端：", providers, flush=True)
print(f"模型加载时间：{load_seconds:.2f} 秒", flush=True)

if "CUDAExecutionProvider" not in providers:
    raise RuntimeError("模型会话没有启用 CUDA，停止验证。")

output_names = [item.name for item in session.get_outputs()]
records = []


def forward(label, token_ids, past, past_length):
    ids = np.asarray([token_ids], dtype=np.int64)
    total_length = past_length + ids.shape[1]
    mask = np.ones((1, total_length), dtype=np.int64)

    binding = session.io_binding()
    binding.bind_cpu_input("input_ids", ids)
    binding.bind_cpu_input("attention_mask", mask)

    # 保留空数组引用，直到本次计算完成。
    empty_inputs = []
    for layer in range(layers):
        for kind in ("key", "value"):
            input_name = f"past_key_values.{layer}.{kind}"
            if past is None:
                empty = np.empty(
                    (1, kv_heads, 0, head_size), dtype=np.float16
                )
                empty_inputs.append(empty)
                binding.bind_cpu_input(input_name, empty)
            else:
                binding.bind_ortvalue_input(
                    input_name, past[f"present.{layer}.{kind}"]
                )

    for name in output_names:
        binding.bind_output(name, "cuda", 0)

    started = time.perf_counter()
    session.run_with_iobinding(binding)
    binding.synchronize_outputs()
    elapsed_ms = (time.perf_counter() - started) * 1000

    outputs = dict(zip(output_names, binding.get_outputs()))

    expected_logits = [1, len(token_ids), vocab_size]
    if list(outputs["logits"].shape()) != expected_logits:
        raise RuntimeError(
            f"logits 形状异常：{outputs['logits'].shape()}"
        )

    # 只把 logits 复制回 CPU 选 token，KV 保留在 GPU。
    logits = outputs["logits"].numpy()
    if not np.isfinite(logits).all():
        raise RuntimeError(f"{label} 的 logits 出现 NaN 或 Inf。")
    next_token = int(np.argmax(logits[0, -1]))

    expected_kv = [1, kv_heads, total_length, head_size]
    for layer in range(layers):
        for kind in ("key", "value"):
            name = f"present.{layer}.{kind}"
            value = outputs[name]
            if list(value.shape()) != expected_kv:
                raise RuntimeError(f"{name} 形状异常：{value.shape()}")
            if value.device_name().lower() != "cuda":
                raise RuntimeError(f"{name} 没有保留在 CUDA 上。")

    record = {
        "phase": label,
        "input_tokens": len(token_ids),
        "past_length": past_length,
        "total_length": total_length,
        "logits_shape": list(logits.shape),
        "kv_shape": expected_kv,
        "next_token_id": next_token,
        "elapsed_ms": elapsed_ms,
    }
    records.append(record)

    print(
        f"{label} 成功 | logits={list(logits.shape)}"
        f" | KV={expected_kv} | 下一 token={next_token}"
        f" | 单次运行={elapsed_ms:.2f} ms",
        flush=True,
    )
    return outputs, next_token


# 使用合法 token ID 检查计算链路；本轮不评价回答内容。
probe_ids = [config["model"]["bos_token_id"], 1000, 1001, 1002]
assert all(0 <= value < vocab_size for value in probe_ids)

try:
    prefill_outputs, next_token = forward(
        "Prefill", probe_ids, past=None, past_length=0
    )
    decode_outputs, _ = forward(
        "Decode", [next_token],
        past=prefill_outputs, past_length=len(probe_ids)
    )
finally:
    profile_path = session.end_profiling()
    print("执行记录：", profile_path, flush=True)

events = json.loads(Path(profile_path).read_text())
counts = collections.Counter()

for event in events:
    args = event.get("args", {})
    provider = args.get("provider")
    op = args.get("op_name")
    if event.get("cat") == "Node" and provider and op:
        counts[(op, provider)] += 1

print("\n实际算子执行后端：", flush=True)
for (op, provider), count in sorted(counts.items()):
    print(f"  {op}: {provider} × {count}", flush=True)

heavy_ops = {
    "MatMul",
    "Gemm",
    "FusedMatMul",
    "GroupQueryAttention",
    "SkipSimplifiedLayerNormalization",
}

bad = [
    {"op": op, "provider": provider, "count": count}
    for (op, provider), count in counts.items()
    if op in heavy_ops and provider != "CUDAExecutionProvider"
]
gqa_cuda = counts[("GroupQueryAttention", "CUDAExecutionProvider")]
matmul_cuda = sum(
    count for (op, provider), count in counts.items()
    if op in {"MatMul", "Gemm", "FusedMatMul"}
    and provider == "CUDAExecutionProvider"
)

summary = {
    "ort_version": ort.__version__,
    "providers": providers,
    "load_seconds": load_seconds,
    "runs": records,
    "operator_execution": [
        {"op": op, "provider": provider, "count": count}
        for (op, provider), count in sorted(counts.items())
    ],
    "heavy_ops_outside_cuda": bad,
    "profile_path": profile_path,
    "passed": not bad and gqa_cuda > 0 and matmul_cuda > 0,
}
(run_dir / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

if not summary["passed"]:
    raise RuntimeError("GPU 算子验证未通过，请保留完整日志。")

print(
    "\nPASS：完整模型 Prefill、带 KV 的 Decode 均执行成功，"
    "Attention 和矩阵乘法确认由 CUDA 执行。",
    flush=True,
)
print("注意：本轮是功能验证，单次耗时不作为性能基准。", flush=True)
