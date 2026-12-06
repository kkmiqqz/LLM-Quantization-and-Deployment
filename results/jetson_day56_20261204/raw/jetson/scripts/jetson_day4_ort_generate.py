"""Offline Qwen ONNX text-generation smoke test; not a throughput benchmark."""
import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from jinja2.sandbox import SandboxedEnvironment
from tokenizers import Tokenizer


def fail_template(message):
    raise ValueError(message)


def make_prompt(model_dir, question):
    cfg = json.loads((model_dir / "tokenizer_config.json").read_text())
    template = cfg.get("chat_template")
    if isinstance(template, list):
        template = {item["name"]: item["template"] for item in template}
    if isinstance(template, dict):
        template = template.get("default")
    if not isinstance(template, str) or not template:
        raise ValueError("tokenizer_config.json 没有可用的默认聊天模板。")
    env = SandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols"],
    )
    env.globals["raise_exception"] = fail_template
    env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
    env.filters["tojson"] = lambda value, **kwargs: json.dumps(
        value, ensure_ascii=False, **kwargs
    )
    special = {}
    for name in ("bos_token", "eos_token", "pad_token"):
        value = cfg.get(name, "")
        special[name] = value.get("content", "") if isinstance(value, dict) else value
    return env.from_string(template).render(
        messages=[{"role": "user", "content": question}],
        add_generation_prompt=True, tools=None, **special,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--question", default="请用两句话解释什么是模型量化。")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 128:
        raise ValueError("本轮验证限制 max-new-tokens 在 1 至 128 之间。")
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((args.model_dir / "genai_config.json").read_text())
    model_cfg = cfg["model"]
    dec = model_cfg["decoder"]
    eos = model_cfg["eos_token_id"]
    eos = set(eos if isinstance(eos, list) else [eos])
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    prompt = make_prompt(args.model_dir, args.question)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not prompt_ids or len(prompt_ids) + args.max_new_tokens > 512:
        raise ValueError("本轮验证要求输入与输出上限合计不超过 512 token。")
    if any(not 0 <= i < model_cfg["vocab_size"] for i in prompt_ids):
        raise ValueError("分词结果超出模型词表。")
    (args.output / "prompt.txt").write_text(prompt, encoding="utf-8")
    print("问题：", args.question, flush=True)
    print("输入 token 数：", len(prompt_ids), flush=True)
    print("采样：贪心；输出上限：", args.max_new_tokens, flush=True)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    # 本轮不启用 profiling，避免把记录开销带入生成循环。
    print("开始加载 FP16 模型……", flush=True)
    load_start = time.perf_counter()
    session = ort.InferenceSession(
        str(args.model_dir / dec["filename"]), sess_options=options,
        providers=[
            ("CUDAExecutionProvider", {
                "device_id": 0, "arena_extend_strategy": "kSameAsRequested",
                'enable_cuda_graph': '0',
                'enable_skip_layer_norm_strict_mode': '1',
            }),
            "CPUExecutionProvider",
        ],
    )
    session.disable_fallback()
    load_seconds = time.perf_counter() - load_start
    providers = session.get_providers()
    actual_cuda = session.get_provider_options().get("CUDAExecutionProvider", {})
    actual_strict = actual_cuda.get("enable_skip_layer_norm_strict_mode")
    print("实际 strict_mode：", actual_strict, flush=True)
    if str(actual_strict).lower() not in {"1", "true"}:
        raise RuntimeError("strict_mode 没有实际启用，停止本轮验证。")

    if "CUDAExecutionProvider" not in providers:
        raise RuntimeError("会话没有启用 CUDA。")
    print("会话后端：", providers, flush=True)
    print(f"模型加载时间：{load_seconds:.2f} 秒", flush=True)
    output_names = [item.name for item in session.get_outputs()]
    layers = dec["num_hidden_layers"]
    kv_heads = dec["num_key_value_heads"]
    head_size = dec["head_size"]

    def step(ids, past, past_length):
        input_ids = np.asarray([ids], dtype=np.int64)
        total_length = past_length + len(ids)
        mask = np.ones((1, total_length), dtype=np.int64)
        binding = session.io_binding()
        binding.bind_cpu_input("input_ids", input_ids)
        binding.bind_cpu_input("attention_mask", mask)
        empty_refs = []
        for layer in range(layers):
            for kind in ("key", "value"):
                name = f"past_key_values.{layer}.{kind}"
                if past is None:
                    empty = np.empty((1, kv_heads, 0, head_size), dtype=np.float16)
                    empty_refs.append(empty)
                    binding.bind_cpu_input(name, empty)
                else:
                    binding.bind_ortvalue_input(name, past[f"present.{layer}.{kind}"])
        for name in output_names:
            binding.bind_output(name, "cuda", 0)
        session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        outputs = dict(zip(output_names, binding.get_outputs()))
        logits = outputs.pop("logits").numpy()
        if list(logits.shape) != [1, len(ids), model_cfg["vocab_size"]]:
            raise RuntimeError(f"logits 形状异常：{logits.shape}")
        if not np.isfinite(logits).all():
            raise RuntimeError("logits 出现 NaN 或 Inf。")
        expected = [1, kv_heads, total_length, head_size]
        for value in outputs.values():
            if list(value.shape()) != expected or value.device_name().lower() != "cuda":
                raise RuntimeError("KV 形状或所在设备异常。")
        return int(np.argmax(logits[0, -1])), outputs, total_length

    generated = []
    records = []
    past = None
    past_length = 0
    ids = prompt_ids
    finish_reason = "length"
    started = time.perf_counter()
    print("开始生成（逐个显示 token ID）：", flush=True)
    for index in range(args.max_new_tokens):
        t0 = time.perf_counter()
        token, past, past_length = step(ids, past, past_length)
        elapsed = time.perf_counter() - t0
        generated.append(token)
        records.append({
            "index": index + 1, "phase": "prefill" if index == 0 else "decode",
            "token_id": token, "step_ms": elapsed * 1000,
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "kv_length": past_length,
        })
        print(f"  {index + 1:02d}: token={token}, KV长度={past_length}, "
              f"本步={elapsed * 1000:.2f} ms", flush=True)
        if token in eos:
            finish_reason = "eos"
            break
        ids = [token]
    generation_seconds = time.perf_counter() - started
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    summary = {
        "ort_version": ort.__version__, "providers": providers,
        "question": args.question, "rendered_prompt": prompt,
        "prompt_token_ids": prompt_ids, "prompt_tokens": len(prompt_ids),
        "generated_token_ids": generated, "generated_tokens_including_eos": len(generated),
        "answer": answer, "finish_reason": finish_reason,
        "max_new_tokens": args.max_new_tokens, "sampling": "greedy",
        "load_seconds": load_seconds, "generation_loop_seconds": generation_seconds,
        "steps": records, "profiling_enabled": False,
        "note": "单次功能验证；生成循环含日志与 logits 回传，不是服务 TTFT 或正式吞吐基准。",
    }
    (args.output / "generation.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output / "answer.txt").write_text(answer, encoding="utf-8")
    print("\n模型回答：\n" + answer, flush=True)
    print("结束原因：", finish_reason, flush=True)
    print("结果目录：", args.output, flush=True)
    if not answer.strip():
        raise RuntimeError("模型没有产生可见回答，请检查聊天模板与输出。")
    print("完成：已执行中文输入、KV 复用和文本解码；请检查回答语义。", flush=True)


if __name__ == "__main__":
    main()
