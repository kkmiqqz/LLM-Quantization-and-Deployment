# Jetson Day 04：持续服务稳定性与 ONNX Runtime CUDA 部署

[前篇](Jetson_Day03_流式时延与前缀KV复用.md) · [总目录](README.md) · [后篇](Jetson_Day05_ORT调优与长输入资源.md)

> 平台：Jetson Orin NX 8GB。模型：Qwen2.5-1.5B-Instruct。服务测试：Q4_K_M（以 4 位权重为主的混合量化）GGUF，20W；ONNX Runtime 测试：FP16 半精度 ONNX 模型。
## 一、实验内容与目的

本次实验在 Jetson Orin NX 上检查大语言模型的持续服务表现，并验证 ONNX 模型通过 CUDA 执行文本生成的能力。

| 实验内容 | 实验目的 |
|---|---|
| 模型服务持续运行测试（Q4_K_M） | 连续约 20 分钟发送顺序请求，观察请求成功率、响应延迟与生成吞吐的变化，并结合温度、功率、内存和交换空间记录判断持续运行表现。 |
| ONNX 模型 GPU 部署与文本生成验证 | 建立 ONNX Runtime CUDA 运行环境，检查模型算子的实际执行后端、KV 缓存衔接，以及中文输入和回答能否正常完成。 |

两项实验分别观察持续服务表现与部署功能。Q4_K_M GGUF 与 FP16 ONNX 的权重精度、运行流程和测量边界不同，因此分别分析结果。

## 二、预备知识

### 2.1 顺序持续请求，不等于并发压力测试

闭环负载可以理解为‘上一条完成，才开始下一条’；并发负载则可能有多条未完成请求同时存在。尾时延关注较慢的请求，例如P95表示约95%的本批观测不超过该值；它不是平均时间。

本轮客户端在上一条请求完成并保存结果后，再发送下一条，属于**闭环、并发数为 1 的连续负载**。它适合观察固定工作负载下的持续运行表现，但没有独立控制外部请求到达率，也没有覆盖并发排队。

客户端计时口径如下：`ttft_ms` 是客户端读到第一段非空正文的延迟，作为 TTFT 的近似；`e2e_ms` 到读到 `[DONE]` 为止。请求后的结果文件写入不计入这两项延迟，但包含在持续测试的总运行窗口中。`server_tps` 沿用服务端内部生成计时，不能用输出 token 数除以 `e2e_ms` 替代。

样本 P95 的计算方法为：将观测值排序，在位置 $(n-1)\times0.95$ 处线性插值。它描述本批样本的经验分位数，不代表任意负载下的长期尾延迟保证。

`cache_prompt: false` 只关闭跨请求的提示词复用。每次回答内部仍正常使用自回归 KV；多次问答不会拼成一条持续增长 20 分钟的上下文。

### 2.2 温度、功率与内存分别说明什么？

| 观测量 | 本日含义 | 解释边界 |
|---|---|---|
| `gpu@…C`、`cpu@…C` | 相应温度传感器读数 | 温度升高不自动等于发生降频 |
| `VDD_IN 当前值/平均值` | 模块输入功率读数 | 本日统计斜杠左侧读数；不等于单独 GPU 功率或整机插座功率 |
| `RAM`、`SWAP` | 系统内存与交换空间占用 | 包含系统及其他进程，不能全部归于模型 |
| 进程 `RSS` | 服务进程的常驻内存 | 不是完整的 GPU 分配量，也不能用虚拟地址空间 `VSZ` 替代 |
| `pswpin`、`pswpout` 增量 | 系统交换页换入、换出活动 | 比仅观察某一时刻的 swap 占用更有助于判断测试期间是否发生交换 |

20W 是本机选择的功耗模式，不代表任何工作负载都会持续消耗 20 W。温度和性能需要一起观察；没有实际 GPU 频率记录时，不能只凭温度或模式上限宣布“没有降频”。

### 2.3 ORT、GenAI 与 I/O Binding

Day13已经把ONNX图与运行时分开。本机安装时还要匹配**wheel**：它是Python预编译安装包，文件名中的`cp310`标识对应的Python接口版本，`aarch64`标识ARM64平台。Windows或x86_64安装包不能直接当作本机安装包使用；GPU包还依赖相应CUDA/cuDNN组件。

**ONNX Runtime（ORT）**执行 ONNX 计算图；**Execution Provider（EP）**负责相应硬件后端；**ORT GenAI**在模型调用之外进一步组织生成、采样、分词和 KV 管理。普通 ORT 已安装，不代表 GenAI 组件也已安装。

本日最终采用普通 ORT CUDA，由 Python 脚本组织生成循环：

1. 将聊天模板生成的文本编码为 token，完整输入执行 Prefill。
2. 从最后位置的 logits 中通过 `argmax` 选择下一个 token。
3. 将 `present` KV 接为下一步的 `past` KV，仅送入新 token。
4. 遇到 EOS 或达到输出上限后停止，将新生成 token 解码为文本。

I/O是输入/输出。默认把数据作为CPU数组交给会话时，运行时可能需要安排设备传递；I/O Binding则显式指定输入和输出所在的缓冲。本实现让KV输出保留在CUDA设备缓冲中，并直接作为下一步输入；本脚本仍将 logits 回传 CPU 选 token。它减少了 KV 的往返传递，但不代表整个生成循环没有传输、分配或 Python 开销。

`genai_config.json` 里的后端配置也不会因为普通 ORT 加载了 `model.onnx` 就自动生效。手写会话需要显式传递所需选项。

## 三、实验设计与测量口径

### 3.1 持续服务

| 条件 | 设置 |
|---|---|
| 模型 / 设备 | Qwen2.5-1.5B-Instruct，GGUF 格式，`Q4_K_M` 混合量化（以 4 位权重为主）；`-ngl 99 -dev CUDA0` |
| 功耗模式 | 20W，ID 3；没有额外执行锁频操作 |
| 线程、batch、microbatch | `-t 4 -b 512 -ub 128` |
| KV / Flash Attention | f16 K、V；`-fa off` |
| 上下文 / 服务槽位 | `-c 2048 --parallel 1` |
| 问题 | 请用两句话解释什么是模型量化。 |
| 请求配置 | 贪心、输出上限 64 token、流式返回、`cache_prompt: false` |
| 请求安排 | 先准备请求 1 次，不纳入统计；正式顺序请求至约 1200 s |
| 监控 | 请求 500 ms 采样间隔；采集温度、模块功率、RAM、SWAP，另存进程与系统计数快照 |

输入和输出 token 数以服务端返回记录为准。服务进程保持常驻，客户端通过本机 `127.0.0.1:8080` 访问。服务二进制的日志没有可核验的源码 commit，结论对应本次程序与参数。

### 3.2 ORT 环境与模型接口

| 组件或模型属性 | 本次记录 |
|---|---|
| 架构 / Python | aarch64 / 3.10.12 |
| JetPack / L4T | 6.2.3+b81 / R36.5.0 |
| CUDA / cuDNN | 12.6 / 9.3.0.75 |
| ORT / ONNX / NumPy | 1.24.0 / 1.17.0 / 1.26.4 |
| ORT 构建标识 | `rel-1.24.0`，commit `526e527c85` |
| 模型权重 | 228 个 FLOAT16 张量；外部权重约 2952.40 MiB |
| ONNX 版本 | IR 10；`ai.onnx` opset 21、`com.microsoft` opset 1 |
| 模型结构 | 28 层，12 个注意力头、2 个 KV 头，head size 128 |
| 图输入 / 输出 | 58 / 57；输入含 56 个历史 KV，输出含 56 个更新 KV |
| 最终关键后端选项 | `enable_skip_layer_norm_strict_mode=1`；`enable_cuda_graph=0` |

KV 的形状为 `[batch, 2, sequence_length, 128]`。FP16 K、V 的理论存储增量为：

$$
M_{\mathrm{KV/token}}
=28\times2\times2\times128\times2\ \mathrm{B}
=28\ \mathrm{KiB/token}.
$$

这是 KV 张量本身的容量，不包括权重、临时缓冲与分配开销。模型配置中的上下文上限为 32768，但本日只验证短输入，不能据配置上限宣称长上下文已通过。

ORT 功能测试未采用统一预热与多次性能采样，也没有与这些生成同步记录资源曲线。20W 的持续服务功耗、温度及内存结果不移用于 ORT 测试。

## 四、操作步骤与核心指令

### 4.1 启动 Q4 单槽位服务

服务使用以下固定参数，运行日志单独保存。

```bash
(
cd "$HOME/qwen-jetson/llama.cpp" || exit 1
service_dir="$HOME/qwen-jetson/results/day4_service"
mkdir -p "$service_dir"

sudo nvpmodel -q > "$service_dir/power_mode.txt" || exit 1
grep -q 'NV Power Mode: 20W' "$service_dir/power_mode.txt" || exit 1
sudo jetson_clocks --show > "$service_dir/clocks_before.txt" || exit 1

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

### 4.2 连续发送请求并采集资源

服务就绪后，在另一终端执行持续测试。客户端的目标时长由脚本内 `duration_s = 20 * 60` 控制；目标到达后不再发新请求，已经开始的请求会正常完成。

```bash
(
cd "$HOME/qwen-jetson/llama.cpp" || exit 1
run_dir="$HOME/qwen-jetson/results/day4_service/sustained_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run_dir"

sudo nvpmodel -q > "$run_dir/power_mode.txt" || exit 1
grep -q 'NV Power Mode: 20W' "$run_dir/power_mode.txt" || exit 1
sudo jetson_clocks --show > "$run_dir/clocks_before.txt" || exit 1
date --iso-8601=seconds > "$run_dir/time_before.txt"
free -h > "$run_dir/memory_before.txt"
cat /proc/vmstat > "$run_dir/vmstat_before.txt"
ps -C llama-server -o pid,rss,vsz,args > "$run_dir/server_process_before.txt"

tegrastats --interval 500 \
  --logfile "$run_dir/tegrastats.log" \
  2> "$run_dir/tegrastats_error.log" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null; wait "$monitor_pid" 2>/dev/null' EXIT

sleep 1
kill -0 "$monitor_pid" 2>/dev/null || exit 1

python3 "$HOME/qwen-jetson/scripts/jetson_day4_sustained.py" \
  "$run_dir" 2>&1 | tee "$run_dir/client.log"
client_status=${PIPESTATUS[0]}

date --iso-8601=seconds > "$run_dir/time_after.txt"
free -h > "$run_dir/memory_after.txt"
cat /proc/vmstat > "$run_dir/vmstat_after.txt"
ps -C llama-server -o pid,rss,vsz,args > "$run_dir/server_process_after.txt"
printf '结果目录：%s\n' "$run_dir"
exit "$client_status"
)
```

这里新增的 `/proc/vmstat` 保存系统累计计数，使用前后差值观察换页活动；`ps` 同时保留 PID 与 RSS，确认测量的是同一个服务进程。`trap` 在测试退出时停止本次启动的监控进程。`PIPESTATUS[0]` 保存 Python 客户端的退出状态，避免把 `tee` 成功当成测试成功。

### 4.3 建立独立 ORT 环境

ORT 测试开始前，停止前台 llama-server，释放其资源。Jetson 使用 ARM64、Python 3.10，需要匹配这两个条件的 wheel。本实验使用 Jetson 对应的普通 `onnxruntime-gpu` wheel，由 Python 脚本管理生成。

关键安装与环境检查如下，离线目录中需已有完整依赖 wheel：

```bash
python3 -m venv "$HOME/qwen-jetson/venvs/ort"
ort_python="$HOME/qwen-jetson/venvs/ort/bin/python"

"$ort_python" -m pip install \
  --no-index \
  --find-links "$HOME/qwen-jetson/results/day4_ort/wheels" \
  numpy==1.26.4 onnx==1.17.0 onnxruntime-gpu==1.24.0

"$ort_python" -m pip check
"$ort_python" -c \
  'import onnxruntime as ort; print(ort.__version__); print(ort.get_available_providers())'
```

`--no-index` 禁止在线索引访问，`--find-links` 指定本地依赖来源。分词与模板渲染还需要`tokenizers`和Jinja2。此前准备的文本生成依赖包使用如下版本；有网络时安装入口为：

```bash
"$ort_python" -m pip install \
  tokenizers==0.21.4 Jinja2==3.1.6 huggingface-hub==0.35.3
"$ort_python" -m pip check
```

离线时将上述版本及其依赖的ARM64/通用wheel放入本地目录，再使用`--no-index --find-links`安装。这里只安装分词与模板组件，不要求重新安装PyTorch；生成直接读取本地模型文件，不通过Hub下载模型。

### 4.4 分层检查：小算子、模型结构与实际执行位置

先用一个结果已知的 MatMul 检查 CUDA 计算及 profile 中的执行后端，再检查完整模型。小算子的预期结果为：

```text
[[19. 22.]
 [43. 50.]]
MatMul 实际执行后端：['CUDAExecutionProvider']
```

检查图结构时避免将约 2.9 GiB 的外部权重一并读入 Python：

```bash
"$HOME/qwen-jetson/venvs/ort/bin/python" - <<'PY'
from collections import Counter
from pathlib import Path
import onnx

path = Path.home() / "qwen-jetson/models/qwen-ort-cuda/model.onnx"
model = onnx.load(str(path), load_external_data=False)
print("输入 / 输出：", len(model.graph.input), len(model.graph.output))
print("权重类型：", Counter(
    onnx.TensorProto.DataType.Name(x.data_type)
    for x in model.graph.initializer
))
print("算子：", Counter((n.domain or "ai.onnx", n.op_type)
                        for n in model.graph.node))
PY
```

完整模型的前向检查使用 4 个合法 token 建立 KV，再输入 1 个 token，核对缓存形状及实际执行后端；随后通过真实文本输入检查生成行为。

### 4.5 配置 CUDA 会话并执行文本生成

按照模型导出配置设置 CUDA 会话，并通过 `get_provider_options()` 检查实际生效值。文本生成入口使用以下后端选项：

```python
providers = [
    ("CUDAExecutionProvider", {
        "device_id": 0,
        "arena_extend_strategy": "kSameAsRequested",
        "enable_skip_layer_norm_strict_mode": "1",
        "enable_cuda_graph": "0",
    }),
    "CPUExecutionProvider",
]
```

`kSameAsRequested` 指定显存 arena 按请求量扩展；strict 选项控制融合归一化的严格计算模式；`enable_cuda_graph=0` 显式关闭 CUDA Graph。官方文档说明 strict 模式可能改善精度并带来性能代价，不能将其当作只影响速度的参数。

文本生成使用 [jetson_day4_ort_generate.py](../scripts/jetson_day4_ort_generate.py)。两项文本用例的执行命令为：

```bash
run_dir="$HOME/qwen-jetson/results/day4_ort/strict_check_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run_dir"

"$HOME/qwen-jetson/venvs/ort/bin/python" -u \
  "$HOME/qwen-jetson/scripts/jetson_day4_ort_generate.py" \
  --model-dir "$HOME/qwen-jetson/models/qwen-ort-cuda" \
  --output "$run_dir/math" \
  --question "1+1等于几？只回答数字。" \
  --max-new-tokens 16

"$HOME/qwen-jetson/venvs/ort/bin/python" -u \
  "$HOME/qwen-jetson/scripts/jetson_day4_ort_generate.py" \
  --model-dir "$HOME/qwen-jetson/models/qwen-ort-cuda" \
  --output "$run_dir/quantization" \
  --question "请用两句话解释什么是模型量化。" \
  --max-new-tokens 64
```

`--max-new-tokens` 限制新生成的 token 数；脚本使用贪心选择，遇到模型配置中的 EOS 可以提前结束。本脚本还限制输入与输出上限合计不超过 512 token，用于本轮短输入功能检查。保存的 `generation.json` 包含实际提示词、token ID、逐步 KV 长度和回答。

## 五、结果与分析

### 5.1 持续服务：599 次成功，平均约 0.122 s 开始返回正文

准备请求之后，正式窗口为 **1201.29 s**。共发出 **599 次请求，成功 599 次、失败 0 次**；全部输入 38 token、输出 30 token、复用 0 token，输出文本相同。最后一条请求在目标窗口结束前开始，正常完成后总时长略超过 1200 s。

| 指标 | 均值 ± 样本标准差 | 中位数 | 样本 P95 |
|---|---:|---:|---:|
| 首段正文延迟 ms | **122.28 ± 7.31** | 119.78 | 135.32 |
| 完整响应时间 ms | **2001.87 ± 20.64** | 2001.15 | 2036.80 |
| 服务端生成 tok/s | **15.43 ± 0.17** | 15.43 | — |

服务端平均输入处理时间为 **118.14 ms**，平均生成计时为 **1879.43 ms**。客户端开始返回正文后仍有大部分生成过程，不能只用首段延迟概括完整回答的等待时间。

### 5.2 分段表现：末段没有出现性能下降

按请求开始时刻分为四个 5 分钟窗口：

| 时间段 min | 成功 / 失败 | 首段正文延迟均值 ms | 完整响应均值 ms | 服务端生成均值 tok/s |
|---|---:|---:|---:|---:|
| 0～5 | 150 / 0 | 122.91 | 2001.74 | 15.44 |
| 5～10 | 149 / 0 | 123.08 | 2004.54 | 15.42 |
| 10～15 | 150 / 0 | 122.11 | 2005.46 | 15.40 |
| 15～20 | 150 / 0 | 121.02 | 1995.76 | 15.47 |

![图1：20分钟内各次请求及五分钟分段均值](../results/jetson_day4_20261203/service_sustained.png)

相对首段，末段首段正文延迟均值下降约 **1.54%**，完整响应下降约 **0.30%**，生成吞吐上升约 **0.22%**。在当前固定短问题、闭环单请求条件下，未观察到随测试推进而持续变慢的现象。

每秒完成请求约为 **0.499 次**，这是该客户端在本次闭环运行中的完成速率，不是通过并发或到达率扫描得到的最大服务容量。零失败也只描述本次 599 次请求，不能推出全天候可靠性或并发 SLO 保证。

### 5.3 温度与功率：升温后性能保持稳定

下表统计整个监控窗口，包含正式测量前的准备阶段；功率均值取各次 `VDD_IN` 左侧读数的样本均值。

| 观测量 | 开始 | 结束 | 峰值 |
|---|---:|---:|---:|
| GPU 温度 °C | 57.56 | 68.25 | **68.63** |
| CPU 温度 °C | 60.78 | 69.88 | **70.63** |
| 系统 RAM，日志单位 MB | 4360 | 4522 | **4534** |
| SWAP，日志单位 MB | 0 | 0 | **0** |

模块功率的全窗口样本均值为 **11.58 W**，观测峰值为 **13.07 W**。这些值不是单独 Decode 的功率，也不是单独 GPU 的功率。

![图2：正式请求窗口内的温度、模块输入功率与系统RAM变化](../results/jetson_day4_20261203/service_telemetry.png)

图2仅展示正式请求窗口，按监控日志的秒级时间戳近似对齐；表中的起止读数与峰值则来自全监控窗口，因此图中起始温度与表中数值不同。

正式窗口前后两段的平均 GPU 温度从约 65.13°C 升至 68.18°C，平均 CPU 温度从约 66.91°C 升至 70.02°C；同期吞吐没有下降。数据支持“本轮升温过程中未出现可见的持续性能退化”。

监控中的 `GR3D_FREQ` 只有利用率，没有 GPU MHz；也没有 EMC 实际频率记录。因而不能进一步断言全程未降频，或把稳定吞吐归因于某个固定 GPU 频率。

### 5.4 内存：系统RAM趋稳，但不能宣称零泄漏

四段正式窗口的系统 RAM 平均值分别约为 **4518.34、4525.82、4526.10、4524.94 MB**，后半段没有持续抬升。SWAP 全窗口为 0；`/proc/vmstat` 中 `pswpin`、`pswpout` 的前后增量均为 0，`pgmajfault`、`oom_kill` 也未增加。

同一服务进程的 RSS 从 **1538.25 MiB** 增至 **1705.77 MiB**，增加 **167.52 MiB**。前快照在准备请求之前，增长可能包含首次请求触发的工作区或缓存分配；系统 RAM 后续趋稳与这种解释相容，但不能据此确定具体分配来源。

因此，本轮可以说**未观察到持续系统RAM增长或交换活动**；仅有前后两次进程 RSS，仍不足以证明不存在内存泄漏。也不能把整机 RAM 或 RSS 的变化直接当作 KV Cache 占用。

### 5.5 ORT分层检查：执行位置、缓存衔接与回答分别验证

初始完整模型测试中，Prefill 输出 logits `[1,4,151936]`、KV `[1,2,4,128]`；接着一步 Decode 输出 logits `[1,1,151936]`、KV `[1,2,5,128]`，形状与历史增长预期一致。

| 两次前向的算子记录 | 执行后端 | 记录次数 |
|---|---|---:|
| GroupQueryAttention | CUDA | 56 |
| MatMul | CUDA | 282 |
| SkipSimplifiedLayerNormalization | CUDA | 112 |
| Cast / Gather 的少量节点 | CPU | 各 2 |

Attention 的 56 次对应 28 层 × 2 次前向；MatMul 的 282 次对应图中 141 个节点 × 2 次。它们证实本次完整模型计算确实经过 CUDA，而不只是后端列表中出现了 CUDA。

这份 profile 与最终文本生成分开采集，只用于确认前向检查阶段的执行位置；最终生成行为另由文本用例检查。

### 5.6 中文输入与文本生成验证

| 用例 | 输入 token | 生成结果 | 新生成 token，含 EOS |
|---|---:|---|---:|
| 算术：1+1等于几？只回答数字。 | 39 | `2` | 2 |
| 请用两句话解释什么是模型量化。 | 38 | 输出相关中文解释 | 32 |

两次文本生成日志均确认 `实际 strict_mode：1`，并正常以 EOS 结束。量化解释为：

> 模型量化是一种将深度学习模型的参数从浮点数转换为固定点数的过程，以减少模型的计算复杂度和内存需求。

这段回答表达了量化降低表示精度与存储需求的基本方向，但只给了一句话，没有完全遵循“两句话”要求；它也没有涵盖量化的全部形式。两个用例用于检查生成行为，不构成系统的模型质量评估。

中文用例的 KV 从 38 增至 69：第一个新 token 由 38-token Prefill 预测，其后 31 次前向各加入一个 token；最后选出的 EOS 不再送回模型，因此无需增长到 70。

两次模型加载分别约 **4.14 s、4.27 s**，中文用例的生成循环约 **6.67 s**。这些是无统一预热的单次运行记录；逐步计时含 logits 回传、CPU 选 token 等工作，整个循环还含日志输出。它们不是 HTTP 首段正文延迟，也不是可用于排名的稳定 Decode 基准。

## 六、踩坑记录

以下问题是在部署过程中实际遇到的异常及其排查过程。

### 6.1 预编译包不匹配与 GPU 发现警告

本机为 ARM64、Python 3.10，安装时未找到匹配的 `onnxruntime-genai-cuda` 预编译包。随后使用 Jetson 对应的普通 ONNX Runtime GPU wheel，通过 Python 脚本管理生成，完成了 CUDA 推理验证。普通 ORT 路径通过，不表示 GenAI 组件也已通过。

导入时曾提示无法读取 `/sys/class/drm/card1/device/vendor`。但结果已知的 MatMul 计算正确，profile 也确认 MatMul 与完整模型主要算子实际由 CUDA 执行。因此，本次警告没有阻止 CUDA 计算；是否成功仍应依据实际执行证据判断。

### 6.2 程序可以执行，却只复述问题

初始中文生成与算术生成都只复述输入，随后正常输出 EOS。此前的完整模型 profile 表明主要算子由 CUDA 执行，KV 形状也正确，但这些检查仍未发现生成行为的问题。

首先读取实际发送的提示词，确认末尾为 `<|im_start|>assistant\n`，并核对输入 token 解码后与提示词一致。脚本只解码新生成 token，也排除了“显示时把输入拼到回答前面”的解释。

### 6.3 缓存路径对照：结果一致不等于正确

随后，在同一个会话中比较 KV 复用与完整前缀重算：每一步均采用重算路径选出的 token，保证下一步两条路径看到相同前缀，同时检查下一 token 和 logits 差异。

KV 复用与完整前缀重算对照共进行 11 步，下一 token **11/11 一致**，都复述算术问题。首步 logits 完全一致，其后观测到的最大逐元素绝对差最高为 **0.109375**。这些差异在本次测试中没有改变 `argmax`，不代表任意输入都会一致，也不能简单把全部差异归为可忽略误差。

两条路径共用同一 ONNX 模型和后端配置，因此它们可能共同受同一问题影响。这个对照缩小了“只有 KV 复用路径出错”的排查范围，**没有证明模型推理正确**。

这个对照和前面的完整模型 profile 都采于 strict 配置修复之前，不能替代修复后会话的数值验证。

### 6.4 遗漏导出配置：补齐严格模式后恢复正常问答

核对 `genai_config.json` 后发现，导出配置要求 `enable_skip_layer_norm_strict_mode=1`，而初始手写 CUDA 会话没有传递它。将该选项补齐，并显式设置 `enable_cuda_graph=0` 后，两次日志均确认 strict 模式实际为 1。

| 用例 | 修复前 | 补齐配置后 |
|---|---|---|
| 算术题 | 原样复述问题 | 回答 `2`，正常结束 |
| 模型量化解释 | 原样复述问题 | 给出相关中文解释，正常结束 |

CUDA Graph 的默认值原本也是 0，因此主要配置差异是补齐 strict 模式。当前模型在补齐配置后恢复了正常问答，strict 模式是关键修复线索；尚未通过逐层数值对照定位内部误差来源，不能据此宣称所有 Jetson 或所有 ORT 模型都存在相同问题。

这次排查说明，算子执行位置正确、张量形状正确，以及两条路径结果一致，都不足以单独证明生成正确。自定义推理脚本还需要核对模型要求的后端配置，并检查实际回答。

## 七、实验结论与适用边界

| 关注点 | 本轮结果支持的判断 | 保留的边界 |
|---|---|---|
| Q4 常驻服务 | 固定短问题连续约20分钟，599次请求均成功，响应与吞吐没有持续下降 | 单请求闭环；未测并发容量或全天候可靠性 |
| 热与功率 | 升温后性能保持稳定；模块平均输入功率11.58 W | 未记录实际GPU频率；不能据此证明从未降频 |
| 内存 | 后半段系统RAM基本稳定，未观察到swap换入换出 | 进程RSS增加167.52 MiB；不能宣布零泄漏 |
| ONNX部署 | 普通ORT CUDA完成完整前向、KV衔接及中文生成 | GenAI组件与TensorRT推理没有因此得到验证 |
| 部署正确性 | 加载、执行位置、缓存一致性、实际回答需要分层检查；后端配置应与导出要求核对 | 形状正确或两条路径一致均不是充分条件 |
| 框架与模型选择 | Q4服务已建立持续基线，FP16 ONNX已建立功能可用路径 | 精度、预热、生成长度、计时边界未统一，不能直接比较框架速度 |

本日对服务侧建立了“请求表现—温度功率—内存与交换”的联合观察，也在 ONNX 部署中明确了执行成功与生成正确的区别。Q4 持续服务与 FP16 ORT 功能验证分别形成证据，避免把不同条件的数据合并成一个性能结论。

## 八、数据与代码

- 持续请求：[jetson_day4_sustained.py](../scripts/jetson_day4_sustained.py) | [请求配置](../results/jetson_day4_20261203/raw/results/day4_service/sustained_20261202_144808/request.json) | [原始逐请求记录](../results/jetson_day4_20261203/raw/results/day4_service/sustained_20261202_144808/requests.jsonl)。
- 持续服务结果：[逐请求CSV](../results/jetson_day4_20261203/request_samples.csv) | [五分钟窗口CSV](../results/jetson_day4_20261203/service_windows.csv) | [监控CSV](../results/jetson_day4_20261203/telemetry.csv) | [原始监控](../results/jetson_day4_20261203/raw/results/day4_service/sustained_20261202_144808/tegrastats.log)。
- 服务配置与进程：[启动日志](../results/jetson_day4_20261203/raw/results/day4_service/server.log) | [时钟快照](../results/jetson_day4_20261203/raw/results/day4_service/sustained_20261202_144808/clocks_before.txt) | [进程RSS前快照](../results/jetson_day4_20261203/raw/results/day4_service/sustained_20261202_144808/server_process_before.txt) | [后快照](../results/jetson_day4_20261203/raw/results/day4_service/sustained_20261202_144808/server_process_after.txt)。
- 最终ORT生成入口：[jetson_day4_ort_generate.py](../scripts/jetson_day4_ort_generate.py) | [修复后的算术结果](../results/jetson_day4_20261203/raw/results/day4_ort/strict_20261203_144500/math/generation.json) | [中文解释结果](../results/jetson_day4_20261203/raw/results/day4_ort/strict_20261203_144500/quantization/generation.json)。
- ORT结构与执行位置：[模型配置](../results/jetson_day4_20261203/raw/results/day4_ort/model_info.txt) | [图结构](../results/jetson_day4_20261203/raw/results/day4_ort/qwen_graph_info.txt) | [初始前向脚本，修复前](../scripts/jetson_day4_ort_forward.py) | [初始profile汇总](../results/jetson_day4_20261203/ort_operator_execution.csv)。
- 异常排查：[KV对照脚本，修复前](../scripts/jetson_day4_ort_compare_kv.py) | [KV逐步对照](../results/jetson_day4_20261203/kv_comparison.csv) | [修复前后生成对照](../results/jetson_day4_20261203/ort_generation.csv) | [ORT逐步记录](../results/jetson_day4_20261203/ort_steps.csv)。
- 汇总与绘图：[jetson_day4_analyze.py](../scripts/jetson_day4_analyze.py) | [分析汇总JSON](../results/jetson_day4_20261203/analysis_summary.json) | [原始结果包](../results/jetson_day4_20261203/raw_results.tar.gz)。

参考：[NVIDIA tegrastats字段说明](https://docs.nvidia.com/jetson/archives/r36.4.3/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)、[ORT CUDA后端配置](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#enable_skip_layer_norm_strict_mode)、[ORT I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)。具体参数、输出与结论以本轮记录为准。
