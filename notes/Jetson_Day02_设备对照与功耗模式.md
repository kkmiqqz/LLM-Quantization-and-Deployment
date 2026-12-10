# Jetson Day 02：CPU/GPU、KV Cache、功耗模式与持续运行验证

> **模型**：Qwen2.5-1.5B-Instruct，Q4_K_M。**平台**：Jetson Orin NX 8GB。

## 一、实验内容与目的

在 Day 1 中，我们确认了 Q4 是最适合端侧的量化格式。今天，我们固定使用 Q4，对其发起四场“极限拷问”：

| 实验 | 固定什么、改变什么 | 要回答什么问题 |
| :--- | :--- | :--- |
| **CPU/GPU 对照** | 固定模型与负载，切换执行设备 | GPU 到底能比 CPU 快多少？两个阶段一样快吗？ |
| **历史深度测试** | 固定生成 64 token，改变初始上下文长度 | 上下文越长，生成速度会掉吗？KV Cache 到底吃多少内存？ |
| **功耗模式对比** | 固定基准参数，切换 10W / 15W / 20W | 给更多的电，到底能不能换来更快的速度？ |
| **持续运行压测** | 固定 20W，连续跑 160 次生成 | 跑久了温度上去了，会不会降频变慢？ |

## 二、预备知识

### 2.1 历史 KV 与分配容量（公摊面积 vs 实际入住）
*   **有效历史**：你真正喂给模型的上下文 token 数（已入住）。
*   **分配容量**：引擎为了防爆仓，提前在显存里预分配好的坑位（公摊面积）。
*   *注意*：你把模型权重压成了 Q4，不代表 KV Cache 也变成了 Q4。本次实验为了保证精度，KV Cache 依然使用 FP16。

### 2.2 功耗模式：不是单纯的“踩油门”，而是“换发动机”
Jetson 的功耗模式（10W/15W/20W），**不是指硬件每秒推进的时钟节拍（频率）**，而是**物理资源的配额上限**。
*   它不仅限制了 CPU/GPU 的**最高频率**和内存控制器（EMC）频率。
*   更致命的是，它限制了 **活跃的 GPU TPC（纹理处理集群）数量**。20W 模式开放了 4 个 TPC，而 10W/15W 只有 2 个。这相当于一个是八缸发动机，一个是四缸发动机，性能差异是结构性的。

### 2.3 持续运行：寻找“温度墙”
短时间跑个分说明不了问题，车载或机器人设备往往要连续工作。持续跑十几分钟，看温度攀升后，芯片会不会因为自我保护而强制降频（掉速）。

## 三、实验设计与测量口径

为公平对比，我们固定了极其严格的共同设置：

| 条件 | 设置 | 控制目的 |
| :--- | :--- | :--- |
| 模型 | 同一 Q4_K_M (934.69 MiB) | 避免混入权重格式变化 |
| CPU 线程 | `-t 4` | 固定软件线程设置 |
| 批处理 | `-b 512 -ub 128` | 固定计算分块方式 |
| KV / FA | `f16` K/V；`-fa off` | 固定缓存精度与 Attention 策略 |
| 执行设备 | CPU：`-ngl 0 -dev none`<br>GPU：`-ngl 99 -dev CUDA0` | 显式区分执行设备 |
| 历史实验 | 初始深度 0/512/1024/2048 | 比较历史影响 |
| **重复次数** | **常规 5 次；持续测试 160 次** | **报告均值，保留默认预热** |
| 系统监控 | `tegrastats` 间隔 500ms | 记录内存、功率、温度 |

## 四、操作步骤与核心指令

### 4.1 CPU / GPU 对照
```bash
# CPU 执行
./build/bin/llama-bench -m qwen-q4.gguf -ngl 0 -dev none -t 4 -b 512 -ub 128 -p 128,512 -n 64 -r 5

# GPU 执行
./build/bin/llama-bench -m qwen-q4.gguf -ngl 99 -dev CUDA0 -t 4 -b 512 -ub 128 -p 128,512 -n 64 -r 5
```

### 4.2 不同历史深度生成（KV Cache 压测）
```bash
# -d 参数：预先填入指定长度的历史 KV，再测新增 token 的生成 (-p 0 关闭独立 Prefill)
./build/bin/llama-bench -m qwen-q4.gguf -ngl 99 -dev CUDA0 -p 0 -n 64 -d 0,512,1024,2048 -r 5 -v
```

### 4.3 功耗模式与持续运行
```bash
# 切换功耗模式 (10W=1, 15W=2, 20W=3)
sudo nvpmodel -m 3

# 持续运行测试：-r 160 表示连续跑 160 次 TG64
./build/bin/llama-bench -m qwen-q4.gguf -ngl 99 -dev CUDA0 -p 0 -n 64 -d 0 -r 160
```

## 五、结果与硬核分析

### 5.1 CPU vs GPU：为什么加速比差了 5 倍？
| 测试项 | CPU (tok/s) | GPU (tok/s) | GPU / CPU 加速比 |
| :--- | :--- | :--- | :--- |
| **Prefill (PP128/512)** | 约 20.9 | 约 515 | **24.7 倍** |
| **Decode (TG64)** | 2.73 | 12.74 | **4.66 倍** |

![图1：Q4 的 CPU/GPU 吞吐与加速比](../results/jetson_day2_20261201/cpu_gpu_comparison.png)

**🔥 深度原理解析**：
*   **Prefill 是算力密集**：CPU 的几个核心根本算不过来庞大的矩阵乘法，而 GPU 有上千个 CUDA 核心，并行计算直接降维打击，所以快了近 25 倍。
*   **Decode 是访存密集**：生成阶段每次只算 1 个 token，算力要求不高。CPU 和 GPU 的瓶颈都在“把模型从共享内存搬出来”这件事上。由于带宽受限，GPU 无法完全发挥，所以只快了 4.6 倍。

### 5.2 历史深度：上下文越长，越慢吗？
固定每次生成 64 个 token，改变初始的历史上下文长度：
| 初始历史 | TG64 (tok/s) | 速度衰减 | 已分配槽位 | 实际 KV 占用 |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 12.72 | 基准 | 256 | 7 MiB |
| 512 | 12.72 | 0% | 768 | 21 MiB |
| 1024 | 12.38 | 2.65% | 1280 | 35 MiB |
| 2048 | 12.13 | **4.67%** | 2304 | 63 MiB |

![图2：初始历史深度对生成吞吐和 KV 分配的影响](../results/jetson_day2_20261201/context_depth_kv.png)

**🔥 深度原理解析**：
1.  **KV 显存计算**：我们的 Qwen 模型有 28 层，2 个 KV 头，FP16 存储。单个 token 的 KV Cache 大小 = `2(K和V) * 28(层) * 2(头) * 128(维度) * 2(字节) = 28 KiB`。2048 长度理论上需 56 MiB，引擎对齐后分配了 63 MiB。
2.  **速度衰减极小**：从 0 增加到 2048 上下文，速度只掉了 4.67%。说明在 2K 长度内，Attention 的计算量增加对整体速度影响不大，真正的瓶颈依然是搬运庞大的模型权重。

### 5.3 功耗模式：多给电真的有用！
| 功耗模式 | PP512 (tok/s) | TG64 (tok/s) | 整机输入功率 (均值) | GPU 温度峰值 |
| :--- | :--- | :--- | :--- | :--- |
| 10W | 512.91 | 12.71 | 9.37 W | 58.41 °C |
| 15W | 515.20 | 12.73 | 9.94 W | 58.44 °C |
| **20W** | **618.29** | **17.28** | **12.72 W** | 63.31 °C |

![图3：三档功耗模式的吞吐与全窗口模块功率](../results/jetson_day2_20261201/power_modes.png)

**🔥 深度原理解析**：
*   10W 和 15W 几乎没区别。因为它们的底层资源配置（只有 2 个 TPC）是一样的。
*   **20W 模式迎来了质变**：TG 生成速度直接飙升了 **36%**！因为 20W 物理解锁了 **4 个 GPU TPC**，计算资源翻倍，并且实际输入功率也拉到了 12.7W。

### 5.4 持续运行：温度上去了，会降频吗？
在 20W 模式下，连续跑了 160 次，耗时约 9 分 23 秒：
*   **整体速度**：均值 **18.20 tok/s**（比短测的 17.28 还高，因为彻底预热了）。
*   **分段稳定性**：首段 18.27，末段 18.18，**衰减仅 0.47%**。
*   **温度表现**：GPU 从 58°C 攀升到了 72°C 峰值，但**没有出现热降频**。

![图4：20W 持续运行的吞吐、温度与模块功率](../results/jetson_day2_20261201/sustained_stability.png)

**结论**：在 20W 模式且散热正常的情况下，持续 10 分钟的满载运行可以保持极其稳定的输出，端侧设备完全扛得住这种推理强度。

## 六、实验结论与工程启示

1. **GPU 是端侧大模型的门票**：无论 Prefill 还是 Decode，GPU 都带来了几倍到几十倍的提升。如果没有 GPU，1.5B 的模型在 Jetson CPU 上跑就是灾难。
2. **20W 是性能甜点**：在散热允许的前提下，20W 模式解锁了翻倍的 TPC 资源，带来了 36% 的生成速度提升，且持续运行极其稳定。
3. **KV Cache 不是长文本的立即死穴**：在 2K 上下文中，KV Cache 的读取只拖慢了 4% 的速度。这意味着 Jetson 跑长上下文对话是完全可行的。

---
## 七、数据与代码
- [原始结果包](../results/jetson_day2_20261201/raw_results.tar.gz)
- [KV 与功耗汇总数据](../results/jetson_day2_20261201/context_kv_summary.csv)
- [监控明细数据](../results/jetson_day2_20261201/telemetry_samples.csv)
- [数据分析与绘图代码](../scripts/jetson_day2_analyze.py)

参考：[llama-bench 测试定义](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)、[NVIDIA tegrastats 字段说明](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)、[NVIDIA 功耗模式与时钟控制](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)。

---
[前篇](Jetson_Day01_ARM部署与共同基准.md) · [总目录](README.md) · [后篇](Jetson_Day03_流式时延与前缀KV复用.md)