# Jetson Day 01：GPU 部署与量化收益的跨平台验证


> **模型**：Qwen2.5-1.5B-Instruct。**平台**：Jetson Orin NX 8GB、RTX 3090。

## 一、实验内容与目的

在 RTX 3090 上跑得快，不代表在端侧（Jetson）也能获得同样的收益。Jetson 的算力、架构、内存带宽和功耗上限，与服务器有天壤之别。

本次实验将同一条 GGUF / llama.cpp 路线迁移到 ARM 架构的 **Jetson Orin NX 8GB** 上。我们要回答两个核心问题：
1. **同机对比**：在受限设备上，从 FP16 换成 Q8/Q4，输入处理（Prefill）和生成（Decode）的速度分别如何变化？内存压力是否减轻？
2. **跨平台验证**：在 3090 上观察到的量化收益趋势，迁移到 Jetson 后是否依然成立？

*(注意：GGUF 权重可以跨架构复制，但 3090 编译的 x86 程序不能直接在 Jetson 运行，本次是在 Jetson 上**原生编译** ARM64 版本。)*

## 二、预备知识

### 2.1 Jetson 的基因：共享内存与功耗墙
Jetson Orin NX 将 ARM CPU 和 NVIDIA GPU 集成在一块板子上。最致命的特点是：**CPU 和 GPU 共享物理 DRAM**。
这里的“8GB 设备”不代表模型能独占 8GB，系统、桌面、后台进程都在抢这块蛋糕。因此，端侧部署不仅看显存，还要看整机内存余量（RAM 和 Swap）。此外，本实验固定使用 **15W 功耗模式**，在极低的功耗墙下榨取算力。

### 2.2 为什么 Prefill 和 Decode 必须分开看？
- **Prefill：处理输入。**模型一次处理多个输入 token，计算各层结果并建立 KV Cache。较多 token 可以共同参与矩阵运算，权重读取成本有机会被分摊。
- **Decode：逐 token 生成。**单序列推理中，每一步通常只新增一个 token，并访问权重与已有 KV。每步计算规模较小，权重搬运和调度开销更容易影响速度。

低位宽减少权重数据，却也需要相应的解包、反量化或量化计算内核。对 Prefill 和 Decode 而言，这些成本的占比不同，所以“模型更小”不能直接推出“两个阶段都更快”。

### 2.3 衡量指标：量化吞吐比
为了排除硬件本身的绝对速度差异，我们定义：
`量化吞吐比 = 量化模型平均吞吐 / FP16 平均吞吐`。
大于 1 表示加速，小于 1 表示吞吐降低。

## 三、实验设计与测量口径

为公平对比，两平台均固定了严格的共同配置（以排除变量干扰）：

| 条件 | 设置 |
| :--- | :--- |
| 源码版本 | `f477f795cb071baf5b8af6488378366a72034ac4` |
| GPU 卸载 | `-ngl 99` (全部层进入 GPU) |
| CPU 线程 | `-t 4` (Jetson 性能受限，统一软件配置) |
| 物理微批次 | `-b 512 -ub 128` |
| KV 类型 / FA | `f16` / `off` (仅比较权重量化，不混入 KV 量化) |
| 测试工作量 | PP128, PP512, TG64 |
| 测试模式 | Jetson 15W (ID: 2) |

*(注：3090 以前用的 batch=2048，为了公平跨平台对比，本次 3090 也补跑了 `b=512` 的相同配置。)*

## 四、操作步骤与核心指令

### 4.1 Jetson 原生编译（ARM64）
```bash
export PATH="/usr/local/cuda/bin:$PATH"
cd "$HOME/qwen-jetson/llama.cpp"

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DLLAMA_BUILD_TESTS=OFF

cmake --build build --config Release -j2 \
  --target llama-cli llama-bench llama-server
```

### 4.2 运行压测（两端相同逻辑）
```bash
# 在 Jetson 和 3090 上分别执行
for tag in q4 q8 f16; do
    ./build/bin/llama-bench \
      -m "你的模型路径/qwen-${tag}.gguf" \
      -ngl 99 -t 4 -b 512 -ub 128 \
      -ctk f16 -ctv f16 -fa off \
      -p 128,512 -n 64 -r 5
done
```

## 五、结果与深度分析

### 5.1 原始吞吐结果
单位：tokens/s，均值 ± 样本标准差，每项 5 次。

| 平台 | 模型 | PP128 | PP512 | TG64 |
| :--- | :--- | :--- | :--- | :--- |
| **Jetson 15W** | FP16 | 674.06 ± 64.25 | 772.54 ± 13.85 | 6.26 ± 0.02 |
| **Jetson 15W** | Q8_0 | 553.11 ± 36.33 | 582.16 ± 13.66 | 10.55 ± 0.03 |
| **Jetson 15W** | Q4_K_M | 517.49 ± 38.45 | 524.99 ± 4.20 | **12.90 ± 0.03** |
| **RTX 3090** | FP16 | 12268.33 ± 2422 | 12283.71 ± 583 | 211.64 ± 0.67 |
| **RTX 3090** | Q8_0 | 9824.69 ± 1664 | 10535.25 ± 625 | 322.60 ± 1.42 |
| **RTX 3090** | Q4_K_M | 8980.99 ± 1276 | 9698.34 ± 457 | **391.93 ± 2.16** |

![图1：共同配置下的吞吐量](../results/jetson_day1_20261130/throughput_comparison.png)

### 5.2 核心发现：量化是一把双刃剑
同机对比，看量化后相比 FP16 的收益倍数：

| 平台 | Q4 / FP16：PP512 (Prefill) | Q4 / FP16：TG64 (Decode) |
| :--- | :--- | :--- |
| **Jetson 15W** | 0.68× (慢了 32%) | **2.06× (快了 106%)** |
| **RTX 3090** | 0.79× (慢了 21%) | **1.85× (快了 85%)** |

**硬核原理解析：**
1. **Decode 阶段（生成）**：Q4 在 Jetson 上从 6.26 飙升到 12.90 t/s（翻倍）。因为 Decode 是**访存瓶颈**，Q4 权重只有 FP16 的 1/4，大幅减少了内存搬运时间。
2. **Prefill 阶段（预填充）**：Q4 反而比 FP16 慢了 32%。因为 Prefill 是**计算密集**，Q4 在计算前需要花大量算力去“反量化”，这个“计算税”拖慢了速度。
3. **跨平台趋势一致**：Jetson 完美复现了 3090 的趋势（Prefill 掉速，Decode 暴涨）。这说明量化收益的规律是可以跨平台迁移的。

![图2：相对同机 FP16 的量化收益](../results/jetson_day1_20261130/quantization_gain.png)

### 5.3 跨平台的绝对性能差距
3090 的 Q4 TG64 达到了 391.93 t/s，是 Jetson（12.90 t/s）的 **30.4 倍**。
这反映了服务器 GPU 和边缘端 15W 芯片在硬件规格（算力、带宽、功耗）上的巨大鸿沟。这也证明了：**端侧部署必须真机实测，绝不能拿云端的跑分来推测端侧的用户体验。**

### 5.4 内存与功耗：端侧的生死线
在 8GB 共享内存的设备上，Q4 的收益不仅在速度，更在资源余量：

| 模型 | 整机 RAM 峰值 | swap 峰值 | 模块输入功率 (均值) | GPU 温度峰值 |
| :--- | :--- | :--- | :--- | :--- |
| **Q4_K_M** | **4720 MB** | 844 MB | **10.03 W** | **62.25 °C** |
| Q8_0 | 5328 MB | 915 MB | 11.56 W | 65.12 °C |
| FP16 | 6558 MB | 1302 MB | 11.95 W | 67.31 °C |

**结论**：FP16 运行时系统 Swap 飙升到了 1.3GB，内存压力极大；而 Q4 不仅把功耗压到了 10W 左右，温度也更低，还给系统和 KV Cache 留下了宝贵的 2GB 内存余量。**在端侧，内存和功耗就是生命线，Q4 是唯一解。**

![图3：Jetson 的内存、功率与温度变化](../results/jetson_day1_20261130/jetson_monitoring.png)

### 5.5 波动分析
3090 上 FP16 PP128 首轮测速约 7938 t/s，随后稳定在 13251+ t/s。这说明冷启动（预热不足）对 Prefill 吞吐有影响。我们保留了所有 5 次重复的原始数据及标准差，确保结论建立在稳定数据之上。

![图4：3090 各次重复的吞吐波动](../results/jetson_day1_20261130/repetition_variability.png)

## 六、实验结论与工程启示

1. **Q4_K_M 是当前端侧（Jetson 15W）的最优解**：它在 Decode 阶段带来了 2 倍的加速，把功耗压到了 10W，同时避免了系统爆内存（Swap）。
2. **量化格式的优势与任务强相关**：如果你的业务是长文本阅读（重 Prefill），Q4 的反量化税会让你变慢；如果是持续对话（重 Decode），Q4 是绝对的王者。
3. **数据压缩视角的印证**：这和数据压缩里的“压缩率—解码开销—端到端速度”完全同理。压缩了存储体积，不代表算得快，必须结合下游任务来选型。

---
## 七、数据与代码
- 汇总表：[benchmark_summary.csv](../results/jetson_day1_20261130/benchmark_summary.csv)
- 原始结果包：[raw_results.tar.gz](../results/jetson_day1_20261130/raw_results.tar.gz)
- 分析脚本：[jetson_day1_analyze.py](../scripts/jetson_day1_analyze.py)


参考：[llama-bench 的测试定义](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench)、[CPU 线程参数](https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp)、[Jetson 共享内存架构](https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html)。

---
[前篇](Day15_Q8权重无损编码分析.md) · [总目录](README.md) · [后篇](Jetson_Day02_设备对照与功耗模式.md)


