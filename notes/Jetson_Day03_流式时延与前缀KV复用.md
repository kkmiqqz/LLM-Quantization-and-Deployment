# Jetson Day 03：模型服务、首段正文延迟与提示词 KV 复用

> **模型**：Qwen2.5-1.5B-Instruct，Q4_K_M。**平台**：Jetson Orin NX 8GB。**功耗模式**：20W。

## 一、实验内容与目的

前两天的压测是用 `llama-bench` 直接跑底层算子。但在真实业务中，模型必须作为服务（如 HTTP Server）常驻，接收用户的请求。
今天我们将模型部署为 HTTP 服务，用客户端发请求，并搞清楚三个核心问题：
1. 用户到底要等多久才能看到第一个字？（TTFT）
2. 输入越长，首字延迟会受多大影响？
3. **开启前缀 KV 复用（Cache Prompt）后，重复的长背景输入能省下多少时间？**

## 二、预备知识

### 2.1 HTTP 服务与流式输出
*   **服务端（Server）**：模型加载在 Jetson 上，监听端口（如 8080）。
*   **客户端（Client）**：发送 HTTP 请求给服务端。
*   **流式输出（Stream）**：模型不会等整段话生成完才返回，而是像打字机一样，生成一点吐一点（SSE 协议）。所以必须区分两个时间：
    *   **TTFT（首段正文延迟）**：从发出请求，到屏幕上蹦出**第一个有意义的字**的时间。
    *   **完整响应时间**：从发出请求，到整段话全部吐完的时间。

### 2.2 什么是前缀 KV 复用（Cache Prompt）？
在 RAG（检索增强）或长文档问答场景中，用户往往会带着一大段相同的背景材料提问（比如“根据这篇报告…”）。
*   **不复用**：每次提问，服务端都要把几百个 token 的背景材料重新做一次 Prefill（计算 KV Cache），非常耗时。
*   **前缀复用**：服务端把上一次算好的 KV Cache 存在显存里。只要新请求的开头包含这段相同的背景，直接“抄作业”跳过 Prefill 计算，瞬间进入 Decode 生成阶段。

## 三、实验设计与测量口径

*   **固定环境**：20W 功耗，4 线程，batch=512，KV f16，单并发槽位（`--parallel 1`）。
*   **三组测试用例**（均使用 `temperature=0`，限制生成 64 token）：
    1.  **短输入无复用**：直接问问题（38 token）。
    2.  **长输入无复用**：加上 8 段重复的背景材料（285 token）。
    3.  **长输入有复用**：同样的 285 token，开启 `cache_prompt=true`。
*   **统计方式**：每组先预热 1 次，再正式测 5 次取均值。

## 四、操作步骤与核心指令

### 4.1 启动单并发服务
```bash
./build/bin/llama-server \
  -m qwen-q4.gguf \
  -ngl 99 -dev CUDA0 -t 4 \
  -b 512 -ub 128 -c 2048 --parallel 1 \
  --host 127.0.0.1 --port 8080
```

### 4.2 检查服务与发请求
```bash
# 检查健康状态
curl --noproxy '*' -sS --max-time 5 http://127.0.0.1:8080/health

# 发送一个中文请求（非流式）
curl --noproxy '*' -sS --max-time 120 \
  http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary '{
    "messages": [{"role": "user", "content": "请用两句话解释什么是模型量化。"}],
    "temperature": 0,
    "max_tokens": 64,
    "stream": false
  }'
```

### 4.3 高能细节：脚本如何精准捕获“首字延迟”？
在流式（SSE）返回中，服务端吐出的第一个数据包往往是个“空壳”（例如只有 `role: assistant`，没有正文）。如果直接计整个 HTTP 请求的时间，或者计算第一个数据包的到达时间，都是**错误**的。

为了测出真实的用户感知延迟，我们的测试脚本做了严格的微秒级打点：
```python
start_ns = time.perf_counter_ns() # 请求发出前打点
with opener.open(request, timeout=120) as response:
    for raw in response:
        received_ns = time.perf_counter_ns()
        # 解析 data: 里的 JSON
        # 如果发现 delta.content 非空（即真正出字了）
        if content:
            first_content_ns = received_ns # 记录首字到达时间
        if "[DONE]" in raw:
            done_ns = received_ns # 记录全部生成结束时间
```
*   **细节1**：计时前先把请求体准备好，避免把 Python 组装 JSON 的时间算进去。
*   **细节2**：读到网络流时立刻打点，然后再去解析 JSON，避免把 CPU 解析 JSON 的时间算成网络延迟。

所以脚本是在请求发出前、读到第一个文本、读到 `[DONE]` 时打点记录。

## 五、结果与硬核分析

### 5.1 接口验证
非流式测试成功生成了中文（尽管模型没完全听话，只回答了一句）。服务端报告生成速度为 **15.21 tok/s**。

### 5.2 核心数据对比
| 请求条件 | 输入/复用/输出 token | **首段正文延迟 (TTFT)** | 完整响应时间 | 服务端生成速度 |
| :--- | :--- | :--- | :--- | :--- |
| **短输入，无复用** | 38 / 0 / 30 | 117.87 ms | 2025.92 ms | 15.19 tok/s |
| **长输入，无复用** | 285 / 0 / 29 | **535.48 ms** | 2493.13 ms | 14.31 tok/s |
| **长输入，有复用** | 285 / 284 / 29 | **85.70 ms** | **2043.86 ms** | 14.30 tok/s |

![图1：三组请求的首段正文延迟、完整响应时间与服务端生成吞吐](../results/jetson_day3_20261202/service_comparison.png)

### 5.3 分析一：长输入会严重拖慢首字延迟
*   对比短输入和长输入（无复用）：输入 token 从 38 增加到 285，**首段延迟从 117ms 飙升到了 535ms**。
*   **底层原因**：因为服务端必须花时间做 Prefill，把这 285 个 token 的 KV Cache 全部算出来，才能开始生成第一个字。服务端日志也证实，输入处理时间从 112ms 涨到了 529ms。

### 5.4 分析二：KV 复用上演“极限反杀”
*   同样都是 285 个 token 的长输入，开启 `cache_prompt` 后，**首段延迟从 535.48ms 断崖式降至 85.70ms，降幅高达 84%！**
*   完整响应时间也减少了 18%。
*   **底层破案**：看服务端内部日志，复用后实际重新处理的输入 token **只有 1 个**！这意味着它直接跳过了 284 个 token 的 Prefill 计算，输入处理时间从 529ms 骤降到 79ms。而生成速度（14.3 tok/s）完全没变，说明**复用只省了 Prefill 的时间，Decode 阶段该算多久还是算多久。**

> **💡 一个有意思的细节：为什么复用了 284 个，还要留 1 个重新算？**
> 因为大模型生成下一个字，必须依赖最后一个 token 的输出特征（Logits）。如果全部复用，就不知道“接下来该接什么词”了，所以引擎会强制回退 1 个 token 重新算一下，获取最新的状态。

### 5.5 分析三：延迟的波动
在图2中可以看到，复用组的第 5 次请求延迟突然飙到了 107ms（前四次都在 80ms 左右）。服务端日志显示，那一次的输入处理时间确实也变长了（100.79ms）。
这说明在边缘设备上，操作系统的后台调度、内存波动等都会引起微小的延迟抖动，但它依然远远快于无复用的 535ms。

![图2：缓存组逐次首段正文延迟与服务端输入处理计时](../results/jetson_day3_20261202/cache_request_latency.png)

## 六、实验结论与工程启示

1. **长文本的首字延迟是体验杀手**：如果没有缓存，用户对着几百字的 Prompt 提问，要等半秒多才能看到第一个字。对于车载或手机端，这个延迟是致命的。
2. **前缀复用是 RAG 的救星**：在带长背景文档的对话中，开启 `cache_prompt` 能把首字延迟压回 85ms 级别，体验提升极其巨大。
3. **分清瓶颈**：复用解决了 Prefill 慢的问题，但无法加速 Decode。如果生成的文本很长，整体的等待时间依然由 Decode 速度决定。

---
## 七、数据与代码
- 流式测试脚本：[jetson_day3_stream.py](../scripts/jetson_day3_stream.py)
- 汇总与绘图：[jetson_day3_analyze.py](../scripts/jetson_day3_analyze.py)
- 服务端日志：[server.log](../results/jetson_day3_20261202/raw/results/day3_service/server.log)
- 完整数据包：[raw_results.tar.gz](../results/jetson_day3_20261202/raw_results.tar.gz)

---
[前篇](Jetson_Day02_设备对照与功耗模式.md) · [总目录](README.md) · [后篇](Jetson_Day04_持续服务与ORT部署.md)

