import sys
import json
import statistics
import time
import urllib.request
from pathlib import Path

output_dir = Path(sys.argv[1])
output_dir.mkdir(parents=True, exist_ok=True)

# 直接访问本机，避免受系统代理设置影响。
opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({})
)

payload = {
    "model": "qwen-q4.gguf",
    "messages": [
        {
            "role": "user",
            "content": "请用两句话解释什么是模型量化。"
        }
    ],
    "temperature": 0,
    "max_tokens": 64,
    "stream": True,
    "stream_options": {"include_usage": True},
    "cache_prompt": False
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

    if cached is not None and cached != 0:
        raise RuntimeError(
            f"第 {index} 次复用了 {cached} 个 token，停止无缓存基线测试。"
        )
    if result["completion_tokens"] is None:
        raise RuntimeError("未收到输出 token 数，请检查已保存的事件。")

    return result


duration_s = 20 * 60

print("先执行一次预热请求。", flush=True)
warmup = measure(0)
if warmup["cached_tokens"] != 0:
    raise RuntimeError("预热请求未确认缓存为 0。")

print("开始连续请求，目标时长 20 分钟。", flush=True)
start_unix = time.time()
start = time.monotonic()
rows = []
consecutive_errors = 0
stop_reason = "duration_reached"

(output_dir / "run_info.json").write_text(
    json.dumps({
        "duration_target_s": duration_s,
        "start_unix_s": start_unix,
        "warmup_excluded": True,
        "cache_prompt": False
    }, indent=2),
    encoding="utf-8"
)

with (output_dir / "requests.jsonl").open("w", encoding="utf-8") as log:
    while time.monotonic() - start < duration_s:
        index = len(rows) + 1
        elapsed_start = time.monotonic() - start
        request_start_unix = time.time()

        try:
            result = measure(index)
            if result["cached_tokens"] != 0:
                raise RuntimeError("未确认提示词缓存为 0。")
            if result["server_tps"] is None:
                raise RuntimeError("缺少服务端生成速度。")
            result["ok"] = True
            consecutive_errors = 0
        except Exception as exc:
            result = {
                "index": index,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}"
            }
            consecutive_errors += 1

        result["elapsed_start_s"] = elapsed_start
        result["elapsed_end_s"] = time.monotonic() - start
        result["request_start_unix_s"] = request_start_unix
        rows.append(result)
        log.write(json.dumps(result, ensure_ascii=False) + "\n")
        log.flush()

        if not result["ok"]:
            print(f"请求 {index} 失败：{result['error']}", flush=True)
        elif index % 30 == 0:
            print(
                f"已运行 {result['elapsed_end_s']/60:.1f} 分钟 | "
                f"请求 {index} | TTFT {result['ttft_ms']:.2f} ms | "
                f"完整响应 {result['e2e_ms']/1000:.3f} s | "
                f"输出 {result['completion_tokens']} token | "
                f"生成 {result['server_tps']:.2f} tok/s",
                flush=True
            )

        if consecutive_errors >= 5:
            stop_reason = "five_consecutive_errors"
            break

actual_duration = time.monotonic() - start

def summarize(items):
    good = [r for r in items if r["ok"]]
    result = {
        "requests": len(items),
        "successes": len(good),
        "failures": len(items) - len(good)
    }
    for key in ("ttft_ms", "e2e_ms", "server_tps"):
        values = [r[key] for r in good]
        result[key] = {
            "mean": statistics.mean(values) if values else None,
            "stdev": statistics.stdev(values) if len(values) > 1 else None
        }
    result["output_token_counts"] = sorted({
        r["completion_tokens"] for r in good
    })
    return result

segments = []
for segment in range(4):
    items = [
        r for r in rows
        if segment * 300 <= r["elapsed_start_s"] < (segment + 1) * 300
    ]
    segments.append(summarize(items))

summary = {
    "stop_reason": stop_reason,
    "actual_duration_s": actual_duration,
    "overall": summarize(rows),
    "segments_5min": segments
}
(output_dir / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

def fmt(value):
    return "NA" if value is None else f"{value:.2f}"

overall = summary["overall"]
print(f"\n结束原因：{stop_reason}")
print(f"正式窗口：{actual_duration:.1f} 秒")
print(
    f"请求：{overall['requests']}，成功：{overall['successes']}，"
    f"失败：{overall['failures']}"
)
print("输出 token 数：", overall["output_token_counts"])

for i, segment in enumerate(segments):
    print(
        f"第 {i*5:02d}—{(i+1)*5:02d} 分钟："
        f"成功 {segment['successes']} / 失败 {segment['failures']} | "
        f"TTFT {fmt(segment['ttft_ms']['mean'])} ms | "
        f"完整响应 {fmt(segment['e2e_ms']['mean'])} ms | "
        f"生成 {fmt(segment['server_tps']['mean'])} tok/s"
    )

print("结果目录：", output_dir)
sys.exit(0 if stop_reason == "duration_reached" else 1)
