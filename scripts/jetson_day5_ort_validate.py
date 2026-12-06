"""Fixed functional checks for Qwen FP16: ORT graph optimization OFF versus ALL.

Run with the existing Jetson ORT venv. This is a correctness check, not a benchmark.
Each configuration loads one session and starts every case with empty history KV.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


CASES = [
    {"id": "math_cn_add", "question": "1+1等于几？只回答数字。", "expected": "2"},
    {"id": "math_cn_multiply", "question": "7乘8等于几？只回答数字。", "expected": "56"},
    {"id": "math_en_subtract", "question": "Answer with only the numeral: 12 minus 5.", "expected": "7"},
    {"id": "extract_device", "question": "文本：设备编号为 JETSON-07，功耗模式为20W。只输出设备编号。", "expected": "JETSON-07"},
    {"id": "json_format", "question": "只输出一个合法 JSON 对象，不要解释或代码块。包含 device 和 power_w 两个字段，值分别为字符串 Jetson 和数字20。", "expected": {"device": "Jetson", "power_w": 20}},
    {"id": "kv_choice", "question": "KV Cache主要保存什么？A. 模型权重 B. 注意力机制中的键和值 C. 最终输出文本。只输出选项字母。", "expected": "B"},
    {"id": "explain_quantization", "question": "请用一句话解释什么是模型量化。", "expected": None},
    {"id": "explain_kv", "question": "请用一句话解释KV Cache为什么能加速自回归生成。", "expected": None},
]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def check_answer(case, answer):
    """Strict task-specific checks; free text requires human review."""
    expected = case["expected"]
    if expected is None:
        return None
    answer = answer.strip()
    if isinstance(expected, dict):
        def unique_object(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError("Duplicate JSON key")
                obj[key] = value
            return obj
        try:
            parsed = json.loads(answer, object_pairs_hook=unique_object)
        except (ValueError, TypeError):
            return False
        return (
            isinstance(parsed, dict) and set(parsed) == set(expected)
            and parsed.get("device") == "Jetson"
            and type(parsed.get("power_w")) in (int, float)
            and parsed["power_w"] == 20
        )
    return answer == expected


def self_check():
    assert len({case["id"] for case in CASES}) == len(CASES)
    assert sum(case["expected"] is not None for case in CASES) == 6
    assert check_answer(CASES[0], " 2\n") is True
    assert check_answer(CASES[0], "答案是2") is False
    assert check_answer(CASES[0], "") is False
    case = CASES[4]
    assert check_answer(case, '{"power_w":20,"device":"Jetson"}') is True
    for wrong in ('{"device":"Jetson","power_w":"20"}',
                  '{"device":"Jetson","power_w":true}',
                  '{"device":"Jetson","power_w":20,"extra":1}',
                  '{"device":"wrong","device":"Jetson","power_w":20}',
                  '```json\n{"device":"Jetson","power_w":20}\n```'):
        assert check_answer(case, wrong) is False
    assert check_answer(CASES[-1], "需要人工检查") is None
    print("PASS：固定用例及自动判定规则检查通过。")


def worker(args):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer
    sys.path.insert(0, str(Path.home() / "qwen-jetson/scripts"))
    from jetson_day4_ort_generate import make_prompt

    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((args.model_dir / "genai_config.json").read_text())
    model, decoder = cfg["model"], cfg["model"]["decoder"]
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    eos = model["eos_token_id"]
    eos = set(eos if isinstance(eos, list) else [eos])
    cuda = {}
    for entry in decoder.get("session_options", {}).get("provider_options", []):
        cuda.update(entry.get("cuda", {}))
    if str(cuda.get("enable_skip_layer_norm_strict_mode")).lower() not in {"1", "true"}:
        raise RuntimeError("Export config must explicitly enable strict mode")
    cuda.update({"device_id": "0", "arena_extend_strategy": "kSameAsRequested", "enable_cuda_graph": "0"})
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL if args.mode == "off"
        else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.enable_profiling = False
    print(f"开始加载模型：图优化={args.mode}，strict=1，intra-op线程=4，忙等=0", flush=True)
    session = ort.InferenceSession(
        str(args.model_dir / decoder["filename"]), sess_options=options,
        providers=[("CUDAExecutionProvider", cuda), "CPUExecutionProvider"],
    )
    session.disable_fallback()
    actual_cuda = session.get_provider_options().get("CUDAExecutionProvider", {})
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("CUDA provider is not active")
    if str(actual_cuda.get("enable_skip_layer_norm_strict_mode")).lower() not in {"1", "true"}:
        raise RuntimeError("Strict mode is not active")
    actual_options = session.get_session_options()
    if actual_options.intra_op_num_threads != 4 or actual_options.get_session_config_entry("session.intra_op.allow_spinning") != "0":
        raise RuntimeError("Unexpected thread settings")
    output_names = [item.name for item in session.get_outputs()]
    layers, heads, width = decoder["num_hidden_layers"], decoder["num_key_value_heads"], decoder["head_size"]
    empty_kv = {
        f"past_key_values.{layer}.{kind}": np.empty((1, heads, 0, width), np.float16)
        for layer in range(layers) for kind in ("key", "value")
    }
    expected_outputs = {"logits"} | {name.replace("past_key_values.", "present.") for name in empty_kv}
    if set(output_names) != expected_outputs:
        raise RuntimeError("Unexpected model output names")
    metadata = {
        "ort_version": ort.__version__, "ort_build": ort.get_build_info(),
        "graph_optimization": args.mode, "intra_op_threads": 4, "intra_op_spinning": 0,
        "providers": session.get_providers(), "actual_cuda_options": actual_cuda,
        "fresh_kv_each_case": True, "sampling": "greedy", "max_new_tokens": 64,
        "model_dir": str(args.model_dir), "cases": CASES,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write_json(args.output / "run_info.json", metadata)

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
        if list(logits.shape) != [1, len(ids), model["vocab_size"]] or not np.isfinite(logits).all():
            raise RuntimeError("Unexpected logits shape or non-finite logits")
        for value in outputs.values():
            if list(value.shape()) != [1, heads, total_length, width] or value.device_name().lower() != "cuda":
                raise RuntimeError("Unexpected KV shape or device")
        return int(np.argmax(logits[0, -1])), outputs, total_length

    records = []
    for case in CASES:
        prompt = make_prompt(args.model_dir, case["question"])
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if not prompt_ids or len(prompt_ids) + 64 > 512:
            raise ValueError("Input plus output limit must not exceed 512 tokens")
        if any(not 0 <= token < model["vocab_size"] for token in prompt_ids):
            raise ValueError("Input token exceeds vocabulary")
        ids, past, length = prompt_ids, None, 0
        generated, kv_lengths = [], []
        finish = "length"
        for _ in range(64):
            token, past, length = step(ids, past, length)
            generated.append(token)
            kv_lengths.append(length)
            if token in eos:
                finish = "eos"
                break
            ids = [token]
        answer = tokenizer.decode(generated, skip_special_tokens=True)
        passed = check_answer(case, answer)
        record = dict(case, prompt=prompt, prompt_token_ids=prompt_ids,
                      generated_token_ids=generated, answer=answer,
                      finish_reason=finish, kv_lengths=kv_lengths, task_check=passed,
                      exact_question_echo=answer.strip() == case["question"].strip())
        records.append(record)
        write_json(args.output / (case["id"] + ".json"), record)
        label = "人工检查" if passed is None else ("通过" if passed else "未通过")
        print(f"{case['id']}: {label} | 输出含EOS={len(generated)} | 结束={finish}\n回答：{answer}", flush=True)
        # Explicitly release this request's GPU KV before the next fresh request.
        past = None
    write_json(args.output / "cases.json", records)
    passed = sum(row["task_check"] is True for row in records)
    print(f"图优化={args.mode}：固定自动检查 {passed}/6；另外2项待人工检查。", flush=True)


def compare(output):
    modes = {mode: json.loads((output / mode / "cases.json").read_text()) for mode in ("off", "all")}
    if any([row["id"] for row in records] != [case["id"] for case in CASES]
           for records in modes.values()):
        raise RuntimeError("Incomplete or unexpected case list")
    rows = []
    for left, right in zip(modes["off"], modes["all"]):
        if left["id"] != right["id"] or left["prompt_token_ids"] != right["prompt_token_ids"]:
            raise RuntimeError("Case or prompt mismatch between configurations")
        rows.append({"id": left["id"], "off_check": left["task_check"], "all_check": right["task_check"],
                     "same_generated_token_ids": left["generated_token_ids"] == right["generated_token_ids"],
                     "off_answer": left["answer"], "all_answer": right["answer"],
                     "off_finish": left["finish_reason"], "all_finish": right["finish_reason"]})
    summary = {"scope": "Eight fixed functional examples; not a general accuracy benchmark or performance test",
               "automatic_checks_per_mode": 6, "manual_checks_per_mode": 2,
               "automatic_passes": {mode: sum(r["task_check"] is True for r in records) for mode, records in modes.items()},
               "same_output_cases": sum(row["same_generated_token_ids"] for row in rows), "cases": rows}
    write_json(output / "comparison.json", summary)
    print("\n固定用例对照：", flush=True)
    for row in rows:
        print(f"{row['id']}: off={row['off_check']} | all={row['all_check']} | token完全一致={row['same_generated_token_ids']}", flush=True)
    print(f"自动检查：{summary['automatic_passes']}，每种配置共6项。", flush=True)
    print(f"输出token完全一致：{summary['same_output_cases']}/8；不一致项需要结合答案判断。", flush=True)
    print("结果目录：", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path.home() / "qwen-jetson/models/qwen-ort-cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("off", "all"), help=argparse.SUPPRESS)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if args.output is None:
        parser.error("--output is required")
    if args.mode:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    query = subprocess.run(["sudo", "-n", "nvpmodel", "-q"], capture_output=True, text=True)
    (args.output / "power_mode.txt").write_text(query.stdout + query.stderr, encoding="utf-8")
    print(query.stdout + query.stderr, flush=True)
    if query.returncode or "NV Power Mode: 20W" not in query.stdout:
        raise RuntimeError("Requires existing 20W mode; run sudo -v and inspect power_mode.txt")
    process = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True)
    if process.returncode == 0:
        raise RuntimeError("llama-server is still running; stop it before this model test")
    if process.returncode != 1:
        raise RuntimeError("Cannot check for llama-server")
    write_json(args.output / "fixed_cases.json", CASES)
    for mode in ("off", "all"):
        command = [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--model-dir", str(args.model_dir), "--output", str(args.output / mode), "--mode", mode]
        with (args.output / (mode + ".log")).open("w", encoding="utf-8") as log:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as child:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                status = child.wait()
        if status:
            raise RuntimeError(f"{mode} execution failed ({status}); inspect {mode}.log")
    compare(args.output)


if __name__ == "__main__":
    main()
