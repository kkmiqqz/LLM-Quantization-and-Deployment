# Jetson Day 03：模型服务、首段正文延迟与提示词 KV 复用

[前篇](Jetson_Day02_设备对照与功耗模式.md) · [总目录](README.md) · [后篇](Jetson_Day04_持续服务与ORT部署.md)

> 模型：Qwen2.5-1.5B-Instruct，Q4_K_M。平台：Jetson Orin NX 8GB。功耗模式：20W。

## 一、实验内容与目的

Day 1、Day 2 使用 llama-bench 比较权重量化、执行设备、历史深度和功耗模式。PP、TG 分别描述输入处理与生成的执行能力，真实服务还需要接收请求、应用聊天模板、分词、采样并返回结果。本日使用 llama-server 将模型作为 HTTP 服务运行，从客户端观察一次问答的响应过程。

| 对照 | 固定什么、改变什么 | 要回答的问题 |
|---|---|---|
| 短输入基线 | 固定 Q4、20W、单请求，关闭提示词复用 | 多久开始回答，多久回答结束？ |
| 输入长度 | 关闭提示词复用，将输入从 38 增至 285 token | 较长输入怎样影响开始回答的等待时间？ |
| 提示词复用 | 保持相同的 285-token 输入，开启前缀 KV 复用 | 重复输入能省掉哪一部分时间？ |

## 二、预备知识

### 2.1 HTTP 接口与流式返回

前面通过终端程序直接运行模型；现在把模型保存在一个持续运行的进程里，其他程序向它发请求。发送请求的一方叫**客户端**，接收并调用模型的一方叫**服务端**。客户端可以是Python脚本或`curl`，不一定是网页。

本机地址`127.0.0.1`表示客户端与服务在同一台设备；8080是此服务使用的端口，后面的`/v1/chat/completions`是接口路径。单槽表示当前配置提供一个请求处理状态位，并不是给GPU只开一个计算线程。

llama-server 将模型加载到一个常驻进程，客户端通过 HTTP 发送 JSON 请求。`/v1/chat/completions` 接受由角色和内容组成的 `messages`，服务端根据模型聊天模板组织输入后生成回答。

非流式请求在回答完成后一次返回结果；流式请求通过 SSE（Server-Sent Events）逐段发送消息。消息通常以 `data:` 开头，`[DONE]` 表示本次输出结束。最初的消息可能只有 `role: assistant`，没有正文，不能把它当作用户已经看到答案。

**消息块数量不等于 token 数量。** 一个消息块可以包含多个 token 的文本，文本解码也可能影响分块。输出 token 数取服务端 `usage.completion_tokens`，不用汉字数或消息块数量替代。

### 2.2 客户端延迟与服务端内部计时

本日采用三个客户端时间点：

- $t_0$：准备好请求体后、调用 HTTP 请求发送函数前。
- $t_{\mathrm{content}}$：客户端读到第一条含非空 `delta.content` 的数据行。
- $t_{\mathrm{done}}$：客户端读到 `[DONE]` 数据行。

由此定义：

$$
T_{\mathrm{first\ content}}=t_{\mathrm{content}}-t_0,\qquad
T_{\mathrm{complete}}=t_{\mathrm{done}}-t_0.
$$

脚本字段 `ttft_ms` 表示**首段正文延迟**，作为客户端 TTFT 的近似测量；它不是直接读取模型内部第一个 token 的生成时刻。完整响应时间以流式结束标记为终点，不包含后续结果文件写入。

客户端通过 Jetson 本机回环地址连接，计时包含本次连接、HTTP 处理和流式读取等开销，不包含服务启动及模型加载。服务端 `timings.prompt_ms`、`predicted_ms` 和 `predicted_per_second` 则采用内部计时边界，分别保留，不能将其与客户端指标混用。这里的生成 tok/s 沿用服务端定义，不用输出 token 数除以完整响应时间代替。

### 2.3 自回归 KV 与跨请求的前缀复用

这里的前缀是输入开头连续相同的token，包括模板标记。两个问题语义相似，不意味着token前缀相同，也不自动产生可复用状态。

生成回答时，模型会使用当前序列已有的 KV，这是自回归推理中的常规缓存。`cache_prompt` 控制的是**当前请求能否复用先前请求的公共前缀 KV**。

因此，`cache_prompt: false` 要求重新处理当前提示词，不代表生成过程中完全关闭 KV Cache。`true` 也不代表任意请求都能命中：是否复用取决于前缀是否匹配、对应状态是否仍可用，应检查返回的缓存 token 数。

模型已经加载、设备已经预热，与提示词是否命中缓存也是两个维度。本日的无复用组在服务常驻状态下重新计算输入；复用组则观察相同提示词重复请求的收益。

## 三、实验设计与测量口径

### 3.1 共同设置

| 条件 | 设置 |
|---|---|
| 模型与设备 | 同一 Q4_K_M；`-ngl 99 -dev CUDA0` |
| 功耗模式 | 20W，模式 ID 3 |
| CPU 线程 / batch / microbatch | `-t 4 -b 512 -ub 128` |
| KV / Flash Attention | f16 K、V；`-fa off` |
| 上下文容量 / 服务槽位 | `-c 2048 --parallel 1` |
| 服务地址 | `127.0.0.1:8080`；请求从 Jetson 本机发出 |
| 请求参数 | `temperature: 0`，`max_tokens: 64`，流式返回 |
| 测量次数 | 每组第 0 次作为准备请求，其后 5 次正式统计 |
| 统计方法 | 均值 ± 样本标准差，同时记录中位数与逐次结果 |

开始前的快照显示：6 个 CPU 核在线，GPU 活跃 TPC 为 4，CPU/GPU/EMC 配置上限分别为 1497.6 MHz、408 MHz、3199 MHz；CPU governor 为 schedutil，EMC `FreqOverride=0`。这些是配置快照，不代表请求期间的实际频率。本日没有额外执行锁频操作。

服务返回的 `system_fingerprint` 为 `b0-unknown`，本包没有可核验的源码 commit 记录。性能结论对应这份程序及其已记录的参数。

### 3.2 三组请求

短问题为“请用两句话解释什么是模型量化。”；长输入在同一问题前添加背景材料。下面的背景段落重复 8 次，用于构造较长输入：

> 模型量化需要同时考虑权重精度、模型体积、推理速度和任务质量。实际收益与硬件、算子实现及输入长度有关。

输入长度使用服务端统计，包含聊天模板等内容，不按文本字符数估计。

| 组别 | 完整输入 token | `cache_prompt` | 正式请求复用 token | 实际输出 token |
|---|---:|---|---:|---:|
| 短输入，无复用 | 38 | false | 0 | 30 |
| 长输入，无复用 | 285 | false | 0 | 29 |
| 相同长输入，复用 | 285 | true | 284 | 29 |

三组按表中顺序在同一服务进程中执行，每组内部依次请求，没有人为注入并发负载。每组第 0 次均保留记录但不计入主表；缓存组第 0 次已经复用了 284 token，不能将它称为冷缓存请求。

两档输入对照同时改变了文本内容，且输出长度相差 1 token，因此主要比较首段正文延迟，不将完整响应差异全部归因于输入长度。缓存对照使用完全相同的提示词，各次输出文本也相同，适合观察前缀复用的影响。

## 四、操作步骤与核心指令

### 4.1 确认功耗模式与本机服务参数

沿用 Day 2 的模式切换方式，选择本机 ID 为 3 的 20W 模式：

```bash
sudo nvpmodel -m 3
sudo nvpmodel -q
sudo jetson_clocks --show

cd "$HOME/qwen-jetson/llama.cpp"
service_dir="$HOME/qwen-jetson/results/day3_service"
mkdir -p "$service_dir"

./build/bin/llama-server --help \
  > "$service_dir/server_help.txt" 2>&1
```

模式切换以实际查询结果为准；涉及重启时，在模式生效后启动服务。`--help` 保存当前二进制支持的参数，避免将其他版本的默认值直接套用到本机。

### 4.2 启动单请求服务

```bash
(
cd "$HOME/qwen-jetson/llama.cpp" || exit 1
service_dir="$HOME/qwen-jetson/results/day3_service"
mkdir -p "$service_dir"

sudo nvpmodel -q | tee "$service_dir/power_mode.txt"
if ! grep -q 'NV Power Mode: 20W' "$service_dir/power_mode.txt"; then
    exit 1
fi
sudo jetson_clocks --show > "$service_dir/clocks_before.txt"

./build/bin/llama-server \
  -m "$HOME/qwen-jetson/models/qwen-q4.gguf" \
  -ngl 99 -dev CUDA0 -t 4 \
  -b 512 -ub 128 \
  -ctk f16 -ctv f16 -fa off \
  -c 2048 --parallel 1 \
  --host 127.0.0.1 --port 8080 \
  2>&1 | tee "$service_dir/server.log"
)
```

本日新增的服务参数如下，其余模型、线程与 KV 参数沿用前两日：

| 参数 | 含义 |
|---|---|
| `-c 2048` | 上下文容量；输入和后续生成共同占用 |
| `--parallel 1` | 一个服务处理槽位；本轮客户端也只顺序发送请求 |
| `--host 127.0.0.1` | 监听本机回环地址 |
| `--port 8080` | 显式指定端口，不依赖程序默认值 |

服务终端持续运行。在另一个Jetson终端检查模型是否加载完成：

```bash
curl --noproxy '*' -sS --max-time 5 \
  http://127.0.0.1:8080/health
```

`--noproxy '*'` 使请求直接连接本机；`/health` 返回 `{"status":"ok"}` 表示就绪。测试结束后通过 Ctrl+C 正常停止前台服务。

### 4.3 用一次中文请求验证接口
在第二个Jetson终端（服务请求端）验证：
```bash
curl --noproxy '*' -sS --max-time 120 \
  http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary '{
    "model": "qwen-q4.gguf",
    "messages": [
      {"role": "user", "content": "请用两句话解释什么是模型量化。"}
    ],
    "temperature": 0,
    "max_tokens": 64,
    "stream": false
  }' \
  | tee "$HOME/qwen-jetson/results/day3_service/smoke_response.json" \
  | python3 -m json.tool --no-ensure-ascii
```

`messages` 指定对话角色与文本；`temperature: 0` 使用贪心采样配置；`max_tokens: 64` 是输出上限，模型可以提前结束。`stream: false` 便于先查看完整回答和统计字段。`--no-ensure-ascii` 直接显示中文，不影响模型输出本身。

本次请求验证了中文输入、聊天接口与模型生成可以连通；它不纳入后面的流式延迟统计。

### 4.4 执行短输入、长输入与缓存对照

三份测量脚本分别保存了请求构造与缓存检查逻辑：

```bash
python3 "$HOME/qwen-jetson/scripts/jetson_day3_stream.py"
python3 "$HOME/qwen-jetson/scripts/jetson_day3_stream_long.py"
python3 "$HOME/qwen-jetson/scripts/jetson_day3_stream_cached.py"
```

三组均设置 `stream: true`，并通过 `stream_options: {"include_usage": true}` 请求返回 token 统计。短输入和长输入基线要求 `cached_tokens=0`；缓存组要求正式请求的 `cached_tokens>0`，同时记录具体数量，不能只根据延迟下降判断命中。

长输入的构造方式是：

```python
background = (
    "模型量化需要同时考虑权重精度、模型体积、推理速度和任务质量。"
    "实际收益与硬件、算子实现及输入长度有关。"
)
prompt = (
    "下面是供参考的背景材料：\n"
    + "\n".join([background] * 8)
    + "\n请用两句话解释什么是模型量化。"
)
```

缓存组使用同一长输入，只将 `cache_prompt` 改为 `true`，相应的检查逻辑改为确认复用。每次请求的原始 SSE、带时间戳的事件、解析结果和组内汇总分别保存。

### 4.5 脚本怎样测到首段正文？

测量使用 `time.perf_counter_ns()` 记录单调高分辨率时间。请求体编码在计时前完成；读到 SSE 数据行后立即记时，再解析 JSON。核心判断如下：

```python
start_ns = time.perf_counter_ns()
with opener.open(request, timeout=120) as response:
    for raw in response:
        received_ns = time.perf_counter_ns()
        # 解析 data:；[DONE] 对应 done_ns。
        # 对普通事件，检查每个 choice 的 delta.content。
        # 第一次遇到非空正文时，将 received_ns 记为 first_content_ns。
```

计时过程中不打印正文、不写结果文件，原始事件先保存在内存中，请求结束后再写入。统计使用 `results[1:]`，排除每组第 0 次；标准差使用 `statistics.stdev`。完整实现见第 7 节脚本链接。

## 五、结果与分析

### 5.1 接口验证：回答与时间字段分别说明什么？

首次非流式验证请求的输入为 38 token，输出 30 token，结束原因为 `stop`。模型能够输出中文，但只回答了一句话，没有完全遵循“两句话”的要求。因此，这个用例验证了服务连通和生成能力，不构成量化后的质量评估。

该请求的服务端输入处理与生成计时分别为 317.80 ms、1907.11 ms，生成速度为 15.21 tok/s。两项内部时间之和约为 2.225 s，不能直接当作客户端完整响应时间，也无法从非流式返回推算客户端首段正文延迟。

### 5.2 三组服务表现

下表均为每组 5 次正式请求的均值 ± 样本标准差；准备请求不计入。

| 请求条件 | 输入 / 复用 / 输出 token | 首段正文延迟 ms | 完整响应时间 ms | 服务端生成 tok/s |
|---|---|---:|---:|---:|
| 短输入，无复用 | 38 / 0 / 30 | 117.87 ± 3.68 | 2025.92 ± 11.05 | 15.19 ± 0.10 |
| 长输入，无复用 | 285 / 0 / 29 | 535.48 ± 6.15 | 2493.13 ± 17.49 | 14.31 ± 0.13 |
| 相同长输入，复用 | 285 / 284 / 29 | **85.70 ± 12.24** | **2043.86 ± 17.22** | 14.30 ± 0.09 |

图 1 同时展示均值、标准差和全部正式样本。两种延迟与生成吞吐采用各自的单位和坐标，分别理解。

![图1：三组请求的首段正文延迟、完整响应时间与服务端生成吞吐](../results/jetson_day3_20261202/service_comparison.png)

短输入平均约 0.118 s 开始返回正文，约 2.026 s 完成回答；第一段正文之后仍需约 1.908 s。当前短问题的等待主要发生在后续生成与返回期间，单独提高 Prefill 速度不等于整段回答按同样比例加速。

### 5.3 增加输入：主要增加开始回答之前的时间

无复用条件下，输入从 38 增至 285 token，首段正文延迟增加约 **417.62 ms，达到 4.54 倍**；完整响应时间增加约 467.20 ms。其中约 0.418 s 的增量位于首段正文返回之前。

服务端计时提供了进一步证据：平均输入处理时间从 **112.87 ms 增至 529.19 ms**，与客户端首段延迟的变化方向一致。这支持“较长输入需要更多输入处理工作，推迟开始回答”的解释。

输入 token 数增加到 7.5 倍，延迟却不是 7.5 倍。固定开销、计算分块和不同规模下的数据复用等均可能影响时间，不能用两个点拟合通用的线性关系。长输入由重复背景材料构造，这两档也不代表任意自然文本的性能曲线。

生成速度从约 15.19 降至 14.31 tok/s。更长历史可能增加生成时 Attention 的工作，但本对照还改变了内容和输出序列，且没有算子分析或同步频率记录，因此不将全部差异归于单一机制。

### 5.4 复用提示词：省掉重复输入计算，生成速度基本不变

保持相同的 285-token 提示词后，开启复用使首段正文延迟从 535.48 ms 降至 85.70 ms：

$$
\text{首段延迟降低比例}
=1-\frac{85.703208}{535.4810332}
\approx84.00\%.
$$

对应延迟比约 **6.25 倍**。完整响应时间减少 **449.26 ms，降低约 18.02%**；首段延迟减少 **449.78 ms**。两项节省几乎相等，说明本次收益主要发生在开始返回正文之前。

服务端内部计时与这一解释一致：

| 内部指标 | 长输入，无复用 | 相同长输入，复用 |
|---|---:|---:|
| 实际重新处理的输入 token | 285 | **1** |
| 平均输入处理时间 | 529.19 ms | **79.80 ms** |
| 平均生成阶段时间 | 1956.92 ms | 1957.98 ms |
| 平均服务端生成速度 | 14.31 tok/s | 14.30 tok/s |

缓存使输入处理平均减少 **449.39 ms**，生成阶段时间则几乎不变。**复用 KV 改变的是历史状态的获取成本，模型仍需基于同样的历史逐 token 生成新答案。** 它没有把上下文缩短，也没有缓存并直接返回整段答案。

完整输入为 285 token，而复用量是 284，日志直接给出原因：

```text
need to evaluate at least 1 token for each active slot (n_past = 285, task.n_tokens() = 285)
n_past was set to 284
```

此实现遇到完整前缀匹配时，仍退回一个 token 重新计算，以取得预测后续 token 所需的分数。因此本轮 `usage.prompt_tokens=285`、`cached_tokens=284`、`timings.prompt_n=1` 是相容的三个统计值。

285-token 缓存组的首段延迟还低于 38-token 无复用组：决定输入阶段工作量的不只是完整输入长度，还包括有多少前缀已可复用。这里的收益来自相同提示词的近完整命中，不直接代表公共前缀较短或频繁被替换时的收益。

### 5.5 命中相同缓存，也可能出现延迟波动

缓存组的首段延迟中位数为 **81.12 ms**；前四次在 77.98～83.78 ms，第五次为 107.19 ms。均值与标准差保留全部正式样本，不删除第五次。

| 正式请求 | 首段正文延迟 ms | 服务端输入处理 ms | 复用 token |
|---:|---:|---:|---:|
| 1 | 78.44 | 72.27 | 284 |
| 2 | 81.12 | 75.12 | 284 |
| 3 | 77.98 | 72.92 | 284 |
| 4 | 83.78 | 77.89 | 284 |
| 5 | 107.19 | 100.79 | 284 |

图 2 展示两类计时。第五次延迟增大时，服务端输入处理时间也同步增大，而且仍复用了 284 token。数据不支持将它解释为缓存未命中，也不能仅凭本机 HTTP 请求就认定波动全部来自网络。

![图2：缓存组逐次首段正文延迟与服务端输入处理计时](../results/jetson_day3_20261202/cache_request_latency.png)

缓存组 TTFT 的 CV 约 14.28%，高于无复用长输入的 1.15%；这既受到第五次样本影响，也与均值降低有关。它仍比无复用组快得多，不能仅比较 CV 判断绝对等待体验。缺少同步温度、功率、频率和调度记录，本轮不进一步定位波动原因。

三组均只有 5 次正式请求，按短输入、长输入、缓存组顺序完成。结果用于描述本次服务基线与机制对照，不用于估计 P95/P99 或判定多用户服务容量。

## 六、实验结论与适用边界

| 部署关注点 | 本轮结果支持的判断 | 适用范围 |
|---|---|---|
| 开始回答的速度 | 短输入约 0.118 s；285-token 无复用输入约 0.535 s | 当前模型、20W、本机单请求 |
| 重复背景或固定前缀 | 相同 285-token 输入复用 284 token，首段延迟降低约 84% | 状态可用且近完整前缀命中 |
| 完整回答的等待 | 缓存使完整响应降低约 18%，没有同步获得 84% 的下降 | 当前 29-token 输出，后续生成仍占较大比例 |
| 生成速度 | 两个长输入组均约 14.3 tok/s，前缀复用主要节省输入处理 | 不把缓存命中当作 Decode 算子加速 |
| 服务测量 | 客户端首段正文、完整响应和内部生成吞吐分别记录 | 不用合成 TG 吞吐直接代替用户等待时间 |

Day 2 的零初始历史 TG64 持续测试约为 18.20 tok/s，本日真实请求为约 14～15 tok/s。历史长度、输出长度、采样及执行流程均有差异，不能将两者的差距全部算作 HTTP 服务开销。

本日建立了单请求的可用服务与响应基线，并通过相同长提示词的缓存对照，区分了输入处理收益与后续生成成本。测量不包含模型启动加载时间，也没有覆盖公网访问、并发排队或回答质量评测。

## 七、数据与代码

- 短输入测量：[jetson_day3_stream.py](../scripts/jetson_day3_stream.py) | [请求与逐次结果](../results/jetson_day3_20261202/raw/results/day3_service/stream_20261202_133447/)。
- 长输入测量：[jetson_day3_stream_long.py](../scripts/jetson_day3_stream_long.py) | [请求与逐次结果](../results/jetson_day3_20261202/raw/results/day3_service/stream_long_20261202_133857/)。
- 提示词复用测量：[jetson_day3_stream_cached.py](../scripts/jetson_day3_stream_cached.py) | [请求与逐次结果](../results/jetson_day3_20261202/raw/results/day3_service/stream_cached_20261202_134309/)。
- 汇总与绘图：[jetson_day3_analyze.py](../scripts/jetson_day3_analyze.py) | [三组汇总 CSV](../results/jetson_day3_20261202/service_summary.csv) | [逐次测量 CSV](../results/jetson_day3_20261202/request_samples.csv) | [对照指标 CSV](../results/jetson_day3_20261202/comparison.csv)。
- 服务记录：[server.log](../results/jetson_day3_20261202/raw/results/day3_service/server.log) | [功耗模式](../results/jetson_day3_20261202/raw/results/day3_service/power_mode.txt) | [时钟快照](../results/jetson_day3_20261202/raw/results/day3_service/clocks_before.txt) | [中文接口验证](../results/jetson_day3_20261202/raw/results/day3_service/smoke_response.json)。
- 完整数据：[原始结果包](../results/jetson_day3_20261202/raw_results.tar.gz) | [分析汇总 JSON](../results/jetson_day3_20261202/analysis_summary.json)。

参考：[llama-server 接口与缓存参数](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)、[服务端前缀与输入处理实现](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp)。参数与行为以本机帮助及本轮日志为准。
