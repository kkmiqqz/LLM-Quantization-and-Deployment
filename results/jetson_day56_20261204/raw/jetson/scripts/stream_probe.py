#!/usr/bin/env python3
"""Native llama-server SSE timing; Python standard library only.

Measures first nonempty text chunk, not an exact GPU/token-level TTFT.
Use chat completions separately for template-correct functional/quality checks.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def request_once(url, prompt, n_predict, ignore_eos, timeout):
    payload = {
        "prompt": prompt, "n_predict": n_predict, "temperature": 0,
        "stream": True, "cache_prompt": False, "ignore_eos": ignore_eos,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    start_wall = time.time()
    start = time.perf_counter()
    first = None
    final = None
    text_parts = []
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            content = event.get("content", "")
            if content:
                if first is None:
                    first = time.perf_counter()
                text_parts.append(content)
            if event.get("stop"):
                final = event
    end = time.perf_counter()
    if final is None or first is None:
        raise RuntimeError("Missing final/content event; inspect server log and API version")
    return {
        "start_unix_s": start_wall, "end_unix_s": time.time(),
        "first_content_s": first - start, "total_s": end - start,
        "timings": final.get("timings"),
        "tokens_predicted": final.get("tokens_predicted"),
        "tokens_evaluated": final.get("tokens_evaluated"),
        "tokens_cached": final.get("tokens_cached"),
        "content": "".join(text_parts),
        "cache_prompt_requested": False, "ignore_eos": ignore_eos,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--prompt", default="Explain model quantization, its benefits and its limitations.")
    p.add_argument("--n-predict", type=int, default=128)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--seconds", type=float, default=0,
                   help="If positive, continuously send requests for at least this duration")
    p.add_argument("--ignore-eos", action="store_true",
                   help="Synthetic fixed-length benchmark; not normal chat")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.n_predict < 1 or a.repeat < 1 or a.warmup < 0 or a.seconds < 0 or a.timeout <= 0:
        p.error("Invalid counts/duration/timeout")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental replacement of previous measurements.
    with a.output.open("x", encoding="utf-8") as out:
        phase = "warmup"
        index = 0
        def run_one(phase, index):
            try:
                row = request_once(a.url, a.prompt, a.n_predict, a.ignore_eos, a.timeout)
            except Exception as exc:
                out.write(json.dumps({"phase": phase, "index": index, "error": str(exc),
                                      "error_unix_s": time.time()}, ensure_ascii=False) + "\n")
                out.flush()
                raise
            row.update(phase=phase, index=index, requested_n_predict=a.n_predict,
                       prompt=a.prompt)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{phase} {index}: first text={row['first_content_s']:.3f}s, "
                  f"total={row['total_s']:.3f}s", file=sys.stderr)
        for index in range(a.warmup):
            run_one("warmup", index)
        deadline = time.perf_counter() + a.seconds
        index = 0
        while (index < a.repeat if a.seconds == 0 else time.perf_counter() < deadline):
            run_one("measured", index)
            index += 1
    print(f"Saved: {a.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
