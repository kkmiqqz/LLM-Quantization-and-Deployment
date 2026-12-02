import json
import statistics
import time
import urllib.request
from pathlib import Path

output_dir = (
    Path.home() / "qwen-jetson/results/day3_service"
    / time.strftime("stream_cached_%Y%m%d_%H%M%S")
)
output_dir.mkdir(parents=True, exist_ok=False)

# 直接访问本机，避免受系统代理设置影响。
opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({})
)

payload = {
    "model": "qwen-q4.gguf",
    "messages": [
        {
            "role": "user",
            "content": "下面是供参考的背景材料：\n模型量化需要同时考虑权重精度、模型体积、推理速度和任务质量。实际收益与硬件、算子实现及输入长度有关。\n模型量化需要同时考虑权重精度、模型体积、推理速度和任务质量。实际收益与硬件、算子实现及输入长度有关。\n模型量化需要同时考虑权重精度、模型体积、推理速度和任务质量。实际收益与硬件、算子实现及输入长度有关。\n模型量化需要同时考虑权重精度、模型体积、推理速度和任务质量。实际收益与硬件、算子实现及输入长度有关。\n模型量化需要同时考虑权重精度、模型体积、推理速度和任务质量。实际收益与硬件、算子实现及输入长度有关。\n模型量化需要同时考虑权重精度、模型体积、推理速度和任务质量。实际收益与硬件、算子实现及输入长度有关。\n模型量化需要同时考虑权重精度、模型体积、推理速度和任务质量。实际收益与硬件、算子实现及输入长度有关。\n模型量化需要同时考虑权重精度、模型体积、推理速度和任务质量。实际收益与硬件、算子实现及输入长度有关。\n请用两句话解释什么是模型量化。"
        }
    ],
    "temperature": 0,
    "max_tokens": 64,
    "stream": True,
    "stream_options": {"include_usage": True},
    "cache_prompt": True
}
body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

(output_dir / "request.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

def measure(index):
    request = urllib.request.Request(
        "http://127.0.0.1:8080/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    first_content_ns = None
    done_ns = None
    texts = []
    usage = {}
    timings = {}
    finish_reason = None
    raw_lines = []
    events = []

    start_ns = time.perf_counter_ns()

    with opener.open(request, timeout=120) as response:
        for raw in response:
            received_ns = time.perf_counter_ns()
            raw_lines.append(raw)
            line = raw.decode("utf-8").strip()

            if not line.startswith("data:"):
                continue

            data = line[5:].strip()
            if data == "[DONE]":
                done_ns = received_ns
                break

            event = json.loads(data)
            events.append({
                "elapsed_ms": (received_ns - start_ns) / 1e6,
                "data": event
            })

            if event.get("error"):
                raise RuntimeError(event["error"])

            if event.get("usage"):
                usage.update(event["usage"])
            if event.get("timings"):
                timings.update(event["timings"])

            for choice in event.get("choices") or []:
                content = (choice.get("delta") or {}).get("content")
                if isinstance(content, str) and content:
                    if first_content_ns is None:
                        first_content_ns = received_ns
                    texts.append(content)

                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]

    # 原始流和事件时间在请求结束后保存，避免文件写入干扰测量。
    (output_dir / f"request_{index:02d}.sse").write_bytes(
        b"".join(raw_lines)
    )
    (output_dir / f"request_{index:02d}_events.json").write_text(
        json.dumps(events, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    if first_content_ns is None or done_ns is None:
        raise RuntimeError("未收到正文或 [DONE]，请保留原始流检查。")

    cached = (
        usage.get("prompt_tokens_details") or {}
    ).get("cached_tokens")
    if cached is None:
        cached = timings.get("cache_n")

    result = {
        "index": index,
        "warmup": index == 0,
        "ttft_ms": (first_content_ns - start_ns) / 1e6,
        "e2e_ms": (done_ns - start_ns) / 1e6,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get(
            "completion_tokens", timings.get("predicted_n")
        ),
        "cached_tokens": cached,
        "server_tps": timings.get("predicted_per_second"),
        "finish_reason": finish_reason,
        "text": "".join(texts),
        "usage": usage,
        "timings": timings
    }

    (output_dir / f"request_{index:02d}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    if index > 0 and (cached is None or cached <= 0):
        raise RuntimeError(
            f"第 {index} 次未确认缓存复用：cached_tokens={cached}，停止测试。"
        )
    if result["completion_tokens"] is None:
        raise RuntimeError("未收到输出 token 数，请检查已保存的事件。")

    return result

print(f"结果目录：{output_dir}", flush=True)
print("预热 1 次，正式测量 5 次。", flush=True)
results = []

for index in range(6):
    result = measure(index)
    results.append(result)

    label = "预热" if index == 0 else f"正式 {index}"
    speed = result["server_tps"]
    speed_text = "未知" if speed is None else f"{speed:.2f}"
    cache_text = (
        "未知" if result["cached_tokens"] is None
        else str(result["cached_tokens"])
    )

    print(
        f"{label}: TTFT={result['ttft_ms']:.2f} ms | "
        f"完整响应={result['e2e_ms']/1000:.3f} s | "
        f"输出={result['completion_tokens']} token | "
        f"缓存={cache_text} | 服务端生成={speed_text} tok/s",
        flush=True
    )

measured = results[1:]
summary = {"runs": 5}

for key in ("ttft_ms", "e2e_ms"):
    values = [r[key] for r in measured]
    summary[key] = {
        "mean": statistics.mean(values),
        "stdev": statistics.stdev(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values)
    }

summary["cache_verified_positive"] = all(
    r["cached_tokens"] is not None and r["cached_tokens"] > 0 for r in measured
)
summary["completion_tokens"] = [
    r["completion_tokens"] for r in measured
]

(output_dir / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n正式测量汇总（不含预热）：")
for key, title in (
    ("ttft_ms", "TTFT"),
    ("e2e_ms", "完整响应时间")
):
    item = summary[key]
    print(
        f"{title}：{item['mean']:.2f} ± "
        f"{item['stdev']:.2f} ms；"
        f"中位数 {item['median']:.2f} ms"
    )

print("全部正式请求均复用了缓存：", summary["cache_verified_positive"])
print("\n最后一次回答：", measured[-1]["text"])
print("\n结果目录：", output_dir)

print("正式请求输入 token 数：", [r["prompt_tokens"] for r in measured])
