# Jetson Day 05：ORT CUDA 性能调优与长输入资源分析

[前篇](Jetson_Day04_持续服务与ORT部署.md) · [总目录](README.md) · [后篇](Jetson_Day06_KV容量与质量验收.md)

## 一、实验内容与目的

前一天完成了 FP16 ONNX 模型在 Jetson 上的 Prefill、带 KV 的 Decode 和中文生成。本篇进一步考察：在模型、输入与生成方式固定时，运行时配置能改变多少性能；输入变长后，时延和内存需求如何变化。

| 实验 | 改变的条件 | 观察的问题 |
| --- | --- | --- |
| 生成基线 | 固定短输入，预热后重复生成 | 首 token 延迟、整段耗时与 Decode 速度是否稳定？ |
| 图优化对照 | ORT 图优化 OFF / ALL | 图优化是否改善当前模型的执行性能？ |
| CPU 配置对照 | intra-op 忙等开关、1 / 4 线程 | GPU 推理是否需要更多 CPU 线程，关闭忙等是否有收益？ |
| 长输入对照 | 完整输入为 128 / 512 / 1024 token | 首 token、Decode、KV 与系统内存如何变化？ |

## 二、预备知识

### 2.1 图优化、CUDA Graph 与线程设置

前面已确认完整生成可执行，本篇一次只改变某项运行配置，并保留其余输入和计时规则。这里的‘优化’是调整执行方式，不是再次训练权重；先把算子、图和CPU调度三层分开。

**ORT 图优化**作用于计算图，例如消除冗余节点、融合算子和调整布局。`ORT_DISABLE_ALL` 与 `ORT_ENABLE_ALL` 是本次对照的两个级别；ALL 表示启用适用的优化，并不表示图中每个算子都会被融合。

**CUDA Graph**用于记录和重放 GPU 执行流程，是另一项机制。本次始终设置 `enable_cuda_graph=0`。因此，“开启图优化后加速”不能写成“CUDA Graph 加速”。

`intra_op_num_threads` 控制 ORT 算子内部 CPU 线程配置，不是 GPU 线程数，也不等于整个进程的线程总数。`session.intra_op.allow_spinning` 控制相关线程池等待任务时是否忙等；关闭忙等可能减少空转，但效果取决于工作负载与实际执行路径。

### 2.2 本地生成计时的边界

本次先完成分词，再开始生成计时。设首个 token 被选出的时刻为 $t_1$，最后一个 token 被选出的时刻为 $t_N$，请求开始为 $t_0$：

$$
T_{\mathrm{first}}=t_1-t_0,\qquad
T_{\mathrm{total}}=t_N-t_0,\qquad
v_{\mathrm{decode}}=\frac{N-1}{t_N-t_1}.
$$

输出数量 $N$ **包含 EOS**；首 token 由处理完整输入的前向得到，其余 $N-1$ 个 token 来自后续 Decode。计时包括 Python 循环、输入构造、IOBinding、执行与同步、logits 取回及选词；不包括模型加载、分词和最后的文本展示。

因此，下面的“首 token 延迟”是**本地 Python 推理链路指标**，不能直接当作此前 HTTP 流式服务的客户端 TTFT，也不能当成纯 GPU Prefill 算子耗时。

### 2.3 KV、logits 与进程内存

CPU数组和CUDA设备缓冲是不同的运行时对象；即使Jetson共享物理DRAM，数组转换、数据副本与同步成本仍可能存在。因此，读回完整词表分数的Python实现也会影响内存和时延，不能只算KV。

Qwen2.5-1.5B 的 FP16 KV 每 token 占用为：

$$
M_{\mathrm{KV/token}}
=2_{K,V}\times28_{层}\times2_{KV头}\times128_{头维度}\times2_{字节}
=28\ \mathrm{KiB}.
$$

这里使用 **2 个 KV 头**，不是 12 个查询头。逻辑 KV 随有效历史长度线性增长，但它只是总内存的一部分。

本模型还输出 `[1, 输入长度, 151936]` 的 FP16 logits。本次脚本把整块 logits 通过 `.numpy()` 取回 CPU，再选择最后一个位置的最大值；长输入下，这部分输出及其主机副本也占内存。不能用“总内存增长”直接反推 KV 大小。

## 三、实验设计与测量口径

| 项目 | 固定条件 |
| --- | --- |
| 设备与系统 | Jetson Orin NX 8GB；系统可见内存约 7608 MiB；JetPack 6.2.3 / L4T R36.5.0 |
| 软件 | Python 3.10.12；ORT 1.24.0；CUDA 12.6；cuDNN 9.3 |
| 模型 | Qwen2.5-1.5B-Instruct，FP16 ONNX，外部权重约 2952.40 MiB |
| 功耗模式 | 20W，ID 3；使用动态频率策略，没有执行锁频命令 |
| 推理方式 | CUDA EP 为主；KV 输出驻留 CUDA，下步直接绑定；CPU 处理选词 |
| 数值设置 | `enable_skip_layer_norm_strict_mode=1`；CUDA Graph 关闭 |
| 内存设置 | CPU memory arena 与 memory pattern 关闭；CUDA arena 使用 `kSameAsRequested` |
| 生成方式 | 贪心选词；上限 64 token；正常遇到 EOS 停止 |
| 重复方式 | 每组加载一次模型，预热 1 次、正式 5 次；每次从空历史 KV 开始 |

短请求均为“请用两句话解释什么是模型量化。”，完整聊天模板分词后为 38 token，输出 32 token（含 EOS）。长输入使用重复背景记录加少量文本补齐，**对完整聊天模板分词后**分别得到 128、512、1024 token，没有截断角色标记；三个长度均输出相同的 34-token 序列。

表中的“均值 ± 标准差”使用正式 5 次请求的样本标准差，排除预热但保留全部正式样本；它不是置信区间。功率为对应窗口 `VDD_IN` 当前读数的样本均值，代表模块输入功率，不是 GPU 单独功率。秒级监控日志与请求窗口近似对齐。

忙等按“开 → 关 → 关 → 开”，线程数按“4 → 1 → 1 → 4”测试，以减弱单向时间漂移。图优化仅做“ALL → OFF”单轮顺序对照，其因果解释需要保留这一限制。

## 四、操作步骤与核心指令

### 4.1 核对模式和运行状态

```bash
sudo nvpmodel -q
sudo jetson_clocks --show
free -h
pgrep -a -x llama-server || true
```

本轮记录应为 `NV Power Mode: 20W`、ID `3`。`jetson_clocks --show` 只查看设置，不锁定频率。独立基准运行期间不同时加载另一份推理模型。

### 4.2 生成基线与图优化

```bash
ort_python="$HOME/qwen-jetson/venvs/ort/bin/python"
base_dir="$HOME/qwen-jetson"

"$ort_python" -u "$base_dir/scripts/jetson_day5_ort_bench.py" \
  --model-dir "$base_dir/models/qwen-ort-cuda" \
  --output "$base_dir/results/day5_ort/bench_$(date +%Y%m%d_%H%M%S)" \
  --threads 4 --warmup 1 --repeats 5 --max-new-tokens 64
```

图优化对照分别使用 `jetson_day5_ort_bench_graph_all.py` 和 `jetson_day5_ort_bench.py`，其核心差别为：

```python
# ALL
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
# OFF
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
```

输入、KV 处理和计时边界保持一致。这两组尚未显式改变忙等选项，不能标成“忙等关闭组”。模型加载时间单独记录，不加进生成耗时。

### 4.3 忙等与线程数对照

```bash
sudo -v

"$ort_python" -u "$base_dir/scripts/jetson_day5_spin_compare.py" \
  --output "$base_dir/results/day5_ort/spin_compare_$(date +%Y%m%d_%H%M%S)"

"$ort_python" -u "$base_dir/scripts/jetson_day5_thread_compare.py" \
  --output "$base_dir/results/day5_ort/thread_compare_$(date +%Y%m%d_%H%M%S)"
```

对照脚本使用 ALL 图优化，分别生成设置不同的独立工作脚本。忙等实验保持 4 线程；线程实验始终关闭忙等。关键配置为：

```python
options.intra_op_num_threads = 4  # 线程实验另设为 1
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
```

脚本同时记录 `tegrastats`、GPU 频率和 cooling device 状态。`sudo -v` 用于预先验证采集系统设置所需的权限，不改变功耗模式。

### 4.4 长输入对照

```bash
"$ort_python" -u "$base_dir/scripts/jetson_day5_ort_context.py" \
  --model-dir "$base_dir/models/qwen-ort-cuda" \
  --output "$base_dir/results/day5_ort/context_$(date +%Y%m%d_%H%M%S)"
```

三个长度分别使用新进程和新会话，均为 ALL、4 线程、忙等关闭。脚本记录每次正式请求前后的 `/proc/vmstat`，以及系统可用内存、温度和频率，帮助区分逻辑 KV 变化与整机资源压力。

## 五、实验结果与分析

### 5.1 基线与图优化

| 配置 | 首 token / ms | 整段生成 / ms | Decode / token·s⁻¹ |
| --- | ---: | ---: | ---: |
| 初始 OFF 基线 | 146.97 ± 7.61 | 5591.81 ± 41.64 | 5.69 ± 0.05 |
| 同轮 OFF 对照 | 156.92 ± 9.47 | 5536.62 ± 22.29 | 5.76 ± 0.03 |
| 同轮 ALL 对照 | **113.63 ± 8.56** | **4609.56 ± 29.30** | **6.90 ± 0.05** |

![ORT图优化对照](../results/jetson_day56_20261204/graph_optimization.png)

以**同轮 OFF**为参照，ALL 的首 token 延迟降低约 **27.6%**，整段耗时降低 **16.7%**，Decode 速度提高 **19.8%**。输出 token 序列保持一致。后面的 ALL 配置对照也多次得到约 6.8～7.0 token/s，支持当前链路存在可重复的性能改善。

这个结果支持在当前模型与实现中使用 ALL；尚不能把收益归因到某一个具体融合，也不能仅凭单轮顺序对照排除全部系统状态差异。ALL 加载约 7.73 s、OFF 约 5.80 s，是各一次会话初始化的观测，不能据此建立稳定的冷启动性能结论。

### 5.2 忙等：没有观察到明确收益

| 执行顺序 | 首 token / ms | 整段 / ms | Decode / token·s⁻¹ | 系统 CPU均值 | 模块功率 / W |
| --- | ---: | ---: | ---: | ---: | ---: |
| 开① | 112.18 | 4629.63 | 6.86 | 69.18% | 14.39 |
| 关① | 116.07 | 4637.96 | 6.86 | 68.79% | 14.29 |
| 关② | 116.99 | 4608.35 | 6.90 | 69.49% | 14.46 |
| 开② | 120.21 | 4582.39 | 6.95 | 69.00% | 14.37 |

每个条件合并两组、共 10 次正式请求后，忙等开的整段均值约 **4606.01 ms**，关为 **4623.15 ms**，差约 **0.37%**。功率均约 14.38 W，系统 CPU 均值也接近。

因此，本次没有观察到关闭忙等带来的明确速度、系统 CPU 或模块功率收益。不能把“配置项成功设置”当成“已经节能”，也不能由此证明该配置对其他负载没有作用。

### 5.3 线程数：1 线程与 4 线程基本接近

| 执行顺序 | 首 token / ms | 整段 / ms | Decode / token·s⁻¹ | 进程 CPU等效核数 | 模块功率 / W |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4线程① | 113.32 | 4557.53 | 6.98 | 0.124 | 13.38 |
| 1线程① | 114.13 | 4577.57 | 6.95 | 0.132 | 13.57 |
| 1线程② | 114.45 | 4624.00 | 6.87 | 0.123 | 13.57 |
| 4线程② | 112.05 | 4582.44 | 6.93 | 0.108 | 13.71 |

“进程 CPU 等效核数”是进程累计 CPU 时间除以生成墙钟时间，例如 0.12 表示平均约占用 0.12 个核。它与监控中跨在线 CPU 核平均的**系统利用率**不同，不能直接相减或互相替代。

合并各 10 次后，4 线程整段约 **4569.99 ms**、Decode **6.96 token/s**；1 线程约 **4600.78 ms**、Decode **6.91 token/s**。1 线程整段慢约 **0.67%**，没有实用层面的明显优势。

![CPU配置对照](../results/jetson_day56_20261204/cpu_options.png)

结果说明：**在当前 GPU 为主的短请求链路中，增加这项 CPU 线程配置没有带来明显吞吐变化。** 尚未通过逐算子计时证明瓶颈位置，不能直接下结论为“纯 GPU 带宽受限”。忙等与线程实验采样到的 GPU 频率均为 408 MHz，未采样到排除表面温度告警后的非零限频设备状态；这也不等于连续监测证明从未发生任何降频。

### 5.4 长输入：首 token 增长明显，Decode 小幅下降

| 完整输入 / token | 首 token / ms | 首 token中位数 / ms | 整段 / ms | Decode / token·s⁻¹ |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 263.71 ± 34.32 | 249.57 | 5049.60 ± 45.54 | 6.90 ± 0.06 |
| 512 | 685.85 ± 73.54 | 653.32 | 5606.72 ± 108.46 | 6.71 ± 0.05 |
| 1024 | 1569.61 ± 91.85 | 1542.27 | 6602.96 ± 105.32 | 6.56 ± 0.04 |

![输入长度与时延](../results/jetson_day56_20261204/context_length.png)

输入从 128 增至 1024 token 时，观测到首 token 均值约为原来的 **5.95 倍**，整段耗时增加 **30.8%**，Decode 速度下降约 **4.9%**。三个长度输出序列相同，排除了输出长短变化对本次整段对照的直接干扰。

首 token 需要处理完整输入，因此对输入长度更敏感；Decode 每步只新增一个 token，但仍需访问历史 KV。不过，下面的资源记录说明，本次增长不能全部解释为隔离条件下的纯计算变化。

| 输入 / token | Prefill后逻辑KV / MiB | 最终KV长度 | 完整logits / MiB | 最低可用内存 / MiB | pswpin增量 | pswpout增量 | major fault增量 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 3.50 | 161 | 37.09 | 795.04 | 7733 | 63 | 7789 |
| 512 | 14.00 | 545 | 148.38 | 624.94 | 1946 | 0 | 2077 |
| 1024 | 28.00 | 1057 | 296.75 | 504.04 | 1399 | 786 | 1528 |

最终 KV 长度为 `输入长度 + 输出数量 − 1`：最后选出的 EOS 尚未再作为下一轮输入，不需要为它额外执行一次前向。表中 KV 是有效张量的逻辑大小，不包括分配器缓存、临时张量与其他副本。

换页计数来自**整个系统**，按 5 个正式请求窗口求和，不能说这些页全部属于 ORT。页面为 4096 B；例如 128-token 档 `pswpin=7733` 对应约 30.21 MiB 的逻辑换入页量。三档 `oom_kill` 增量均为 0，但没有 OOM 不代表没有内存压力。

长输入还让完整 logits 从 37.09 MiB 增至 296.75 MiB。当前脚本整块取回 logits，因此这条曲线包含当前输出处理方式的成本，不能直接当成优化后的端侧推理上限。

## 六、踩坑记录

### 6.1 表面高温提示不等于已经热降频

实验中出现了“Caution - Hot surface. Do Not Touch.”。现场终端检查发现，CPU/GPU 的 70°C 触发点关联 `hot-surface-alert`，99°C 的相关触发点才关联所列 CPU/GPU 限频设备；内核日志记录的是表面温度告警状态切换，风扇控制服务为 active。

这些现场输出说明了该提示的来源，**不能仅凭弹窗认定性能已被热降频**。反过来，单次查看 cooling state 为 0，也不足以证明整个测试都没降频。后续忙等、线程、长输入对照增加了频率与 cooling state 采样；结论限于采样记录。表面温度告警仍应正常保留，不应为了测试关闭保护。

### 6.2 功耗模式必须看记录，不能靠记忆

一次忙等测试在启动前因模式检查失败而中止，查询得到的是 MAXN、ID 0。它没有进入正式性能测量，不纳入上面的结果。后续有效对照的模式文件均记录为 20W、ID 3。

没有证据说明此次模式变化是温度自动触发；目录名写着“20W”也不能替代 `nvpmodel -q` 的实际输出。同理，仅加 `_sdpa`、`_all` 等目录后缀不会改变运行时设置。

### 6.3 zram 占用与远程桌面后台负载

长输入测试后，现场检查发现 swap 来自 6 个 zram 设备。其未压缩数据合计约 2183.7 MiB，压缩数据约 475.6 MiB，实际总内存开销约 507.1 MiB。zram 把换出页压缩后放在 RAM 中，因此“Swap 用了约 2.1 GiB”不等于磁盘传输了 2.1 GiB，也不等于额外占用了同样多的物理内存。

同时，空闲采样中的系统 CPU 仍较忙，Xorg、GNOME、ToDesk、NoMachine 等进程位于 CPU 排名前列。这解释了为什么“系统 CPU 约 50%”不能直接写成“ORT 使用约 50% CPU”；已有数据也不能精确量化后台程序给每次请求增加了多少延迟。

以上温区映射、zram 和 `top` 数字来自现场终端输出，单独标注来源；压缩包中的原始监控与资源 JSON 以各自实际记录为准。

## 七、实验结论与适用边界

当前 FP16 ORT 链路采用 **ALL 图优化、strict mode=1、4 个 intra-op 线程、忙等关闭**，可作为已验证配置。其中 ALL 有明显的本地性能收益；4 线程和忙等关闭属于当前保留配置，未证明它们是全局最优或具有明确节能优势。

短输入可得到约 6.9 token/s 的本地 Decode 速度。长输入下，逻辑 KV 增长较小，但 logits、执行工作区和系统后台共同影响内存余量，正式窗口也确实出现了换页。部署预算应覆盖整个运行链路，不能只计算权重加 KV。

这些数值不用于给 ORT FP16 与此前 llama.cpp Q4 排出“框架快慢”：两者权重精度、接口、采样处理与计时范围不同。功能一致性和量化质量另见[Jetson Day06](Jetson_Day06_KV容量与质量验收.md)。

## 八、数据与代码

> - 基线代码：[jetson_day5_ort_bench.py](../scripts/jetson_day5_ort_bench.py)；图优化版本：[jetson_day5_ort_bench_graph_all.py](../scripts/jetson_day5_ort_bench_graph_all.py)。
> - 忙等代码：[jetson_day5_spin_compare.py](../scripts/jetson_day5_spin_compare.py)；线程代码：[jetson_day5_thread_compare.py](../scripts/jetson_day5_thread_compare.py)；长输入代码：[jetson_day5_ort_context.py](../scripts/jetson_day5_ort_context.py)。
> - 统计与绘图代码：[jetson_day56_analyze.py](../scripts/jetson_day56_analyze.py)；逐次测量：[performance_samples.csv](../results/jetson_day56_20261204/performance_samples.csv)；分组统计：[performance_runs.csv](../results/jetson_day56_20261204/performance_runs.csv)；CPU条件合并统计：[cpu_options_pooled.csv](../results/jetson_day56_20261204/cpu_options_pooled.csv)。
> - 长输入资源：[context_resources.csv](../results/jetson_day56_20261204/context_resources.csv)；忙等原始窗口汇总：[comparison.json](../results/jetson_day56_20261204/raw/jetson/results/day5_ort/spin_compare_20261203_174646/comparison.json)；线程原始窗口汇总：[comparison.json](../results/jetson_day56_20261204/raw/jetson/results/day5_ort/thread_compare_20261203_211733/comparison.json)。

参考：[ORT 图优化](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)、[线程配置](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)、[IOBinding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)、[Linux zram](https://www.kernel.org/doc/html/latest/admin-guide/blockdev/zram.html)。
