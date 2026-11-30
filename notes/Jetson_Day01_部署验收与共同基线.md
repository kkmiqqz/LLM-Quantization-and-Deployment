# Jetson Day 1：GPU 部署验收与 RTX 3090 共同基线

>模型：Qwen2.5-1.5B-Instruct。设备：Jetson Orin NX 8GB、RTX 3090。
>
> **进度：Day 1 部署验收完成，并提前完成 Day 2 的三档 GPU 基准和跨平台对照。Q4 纯 CPU 对照、KV、HTTP 服务与持续运行实验尚未完成。** 原计划中的小基准用于检查流程，本次已由更完整的 PP128/PP512/TG64 正式基准覆盖，无需为了凑原长度重复试跑。

## 1. 这次验证什么

此前量化和推理测试运行在 RTX 3090 上。本次把同一条 GGUF/llama.cpp 路线迁移到 ARM 设备，依次确认：软件能构建、模型能正确加载、模型层确实卸载到 GPU，以及量化收益在受限设备上是否仍然成立。

JetPack 提供 Jetson 平台的软件组件；L4T 对应底层系统与驱动；CUDA 提供 GPU 计算运行和编译能力；llama.cpp 负责读取 GGUF、建立计算图并调度后端。GGUF 权重可以跨架构复制，但 3090 编译出的 x86 程序不能直接在 ARM64 上运行。本次是在 Jetson 上**原生编译**，不是交叉编译。

Jetson 的 CPU/GPU 共享物理 DRAM，系统、桌面、权重、KV 和工作区都要使用这 8GB。程序报告的约 7608 MiB GPU 可见内存，不是系统 RAM 之外又多了一块独立显存。

## 2. 环境与部署证据

| 项目 | 记录 |
|---|---|
| Jetson 架构 / 系统 | aarch64，Ubuntu 22.04；已导出的内核记录为 `5.15.185-tegra` |
| JetPack / L4T | 终端核验：JetPack `6.2.3+b81`，L4T `R36.5.0` |
| CUDA 编译工具 | 终端核验：`12.6 / V12.6.68`，位于 `/usr/local/cuda/bin/nvcc` |
| Python | 终端核验：系统 Python `3.10.12`，可正常启动 |
| 功耗配置 | 实测查询为 **15W，模式 ID 2**；本轮不切换模式、不执行锁频命令 |
| 源码版本 | 两端保留 `f477f795cb071baf5b8af6488378366a72034ac4` |
| GPU 验收 | CUDA 识别 `Orin`，计算能力 `8.7`；三档模型均为 `offloaded 29/29 layers to GPU` |

JetPack、L4T、CUDA 和 Python 的具体版本来自准备阶段终端记录；当前两份结果包中的 `environment.txt` 直接保留了架构、内核、源码版本等信息，未包含全部安装包版本。3090 的 `nvidia-smi` 显示 CUDA 13.0 是驱动支持版本，不能据此认定实际使用了 CUDA Toolkit 13.0。

源码通过 3090 导出后传输到板端；本次导出的源码没有 `.git`，因此 Jetson 程序显示 `b0-unknown`，结果 JSON 中的 build commit 为 `unknown`。这不等于构建失败：版本追溯依赖随包保留的 `environment.txt` 和准备阶段源码/校验记录。

构建使用的关键设置如下；源码获取和依赖安装在准备阶段完成：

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

首次问答使用 Q4、context=2048、贪心解码，成功生成中文并退出，屏幕记录为 Prompt **265.1 t/s**、Generation **11.6 t/s**。这是部署验收，提示词较短且只运行一次，不与后面的 bench 数据混为一组。命令如下：

```bash
"$HOME/qwen-jetson/llama.cpp/build/bin/llama-cli" \
  -m "$HOME/qwen-jetson/models/qwen-q4.gguf" \
  -ngl 99 -c 2048 -b 512 -ub 128 -t 4 -n 128 \
  --seed 42 --temp 0 --single-turn --perf \
  -p "请用三句话解释模型量化，并说明它的一项优点。"
```

## 3. 先对齐测试，再比较硬件

旧 3090 基准实际采用 batch=2048、microbatch=512、128 线程、Flash Attention 自动策略，不能直接与新 Jetson 配置计算严格的性能比。因此在两端补跑共同设置：

| 项目 | 本轮统一条件 |
|---|---|
| 模型 | FP16、Q8_0、Q4_K_M；使用此前迁移的 GGUF |
| 测试长度 | PP128、PP512、TG64；历史深度为 0 |
| batch / microbatch / 线程 | 512 / 128 / 4 |
| KV / Flash Attention | FP16 / 关闭（JSON 记录为 0） |
| GPU | 请求 `-ngl 99`，加载日志确认实际 29/29 层 |
| 重复 | 每项 5 次，保留默认预热，保留全部正式样本 |
| Jetson 监控 | 500ms 采样，Q4 → Q8 → FP16 顺序执行 |

`llama-bench` 使用内部构造的 token，PP 与 TG 是独立测试；TG64 不是“输入 512 token 后再生成 64 token”。它不包含分词和采样时间，不能等同于端到端延迟或 TTFT。中文固定提示词留给后续真实文本和质量测试使用。

同配置用于比较完整平台表现，并不是把 CPU、GPU、驱动和内核差异全部隔离的硬件微基准，也不代表每个平台已经调到最优。两端结果中的模型张量字节数相同，但本轮结果包没有 GGUF 文件 SHA256，张量大小一致本身不能证明文件逐字节相同；准备阶段传输校验记录应另行保留。

### 3.1 Jetson：三档 GPU 基准的核心指令

以下保留当天测试的核心参数，省略结果保存和监控流程。**实验已经完成，不需要为了补笔记重跑。**测试保持当前 15W 模式，关闭其他模型推理任务，不并行传输模型。以下两端命令分别启动三次 benchmark，与当天逐模型执行的方式一致；仅使用默认表格格式显示输出，原始 JSON 已归档。

在 **Jetson 终端**执行；本机帮助已确认支持 `-fa off`。

```bash
export PATH="/usr/local/cuda/bin:$PATH"
cd "$HOME/qwen-jetson/llama.cpp"

for tag in q4 q8 f16; do
    ./build/bin/llama-bench \
      -m "$HOME/qwen-jetson/models/qwen-${tag}.gguf" \
      -ngl 99 -t 4 \
      -b 512 -ub 128 \
      -ctk f16 -ctv f16 -fa off \
      -p 128,512 -n 64 -r 5
done
```

### 3.2 RTX 3090：相同配置的核心指令

在 **3090 服务器终端**执行；使用相同源码提交，模型文件仍位于 `/root/rivermind-data/models/`。

```bash
cd /root/rivermind-fs/llama.cpp

for tag in q4 q8 f16; do
    ./build/bin/llama-bench \
      -m "/root/rivermind-data/models/qwen-${tag}.gguf" \
      -ngl 99 -t 4 \
      -b 512 -ub 128 \
      -ctk f16 -ctv f16 -fa off \
      -p 128,512 -n 64 -r 5
done
```

两段命令的测量参数完全一致，只有本机程序和模型路径不同。循环依次测试 Q4、Q8、FP16，每档输出 PP128、PP512、TG64，合计每台机器 9 条结果；每项重复 5 次，保留默认预热。

- `-ngl 99`：请求全部模型层卸载至 GPU，实际以加载日志为准。
- `-b 512 -ub 128`：逻辑 batch 和计算 microbatch。
- `-ctk f16 -ctv f16 -fa off`：固定 KV 类型并关闭 Flash Attention。
- `-p 128,512 -n 64 -r 5`：两个 Prefill 长度、一种 Decode 长度，各测 5 次。

## 4. 正式结果

单位为 tokens/s，`均值 ± 样本标准差`，每项 5 次。

| 平台 | 模型 | PP128 | PP512 | TG64 |
|---|---|---:|---:|---:|
| Jetson 15W | FP16 | 674.06 ± 64.25 | 772.54 ± 13.85 | 6.26 ± 0.02 |
| Jetson 15W | Q8_0 | 553.11 ± 36.33 | 582.16 ± 13.66 | 10.55 ± 0.03 |
| Jetson 15W | Q4_K_M | 517.49 ± 38.45 | 524.99 ± 4.20 | 12.90 ± 0.03 |
| RTX 3090 | FP16 | 12268.33 ± 2422.15 | 12283.71 ± 583.75 | 211.64 ± 0.67 |
| RTX 3090 | Q8_0 | 9824.69 ± 1664.65 | 10535.25 ± 625.85 | 322.60 ± 1.42 |
| RTX 3090 | Q4_K_M | 8980.99 ± 1276.43 | 9698.34 ± 457.72 | 391.93 ± 2.16 |

图 1 将两平台、两阶段分开显示，误差线为标准差；各面板纵轴刻度独立。

![图1：共同配置的吞吐对比](../results/jetson_day1_20261130/throughput_comparison.png)

**实测结论：**本轮 PP128/PP512 均为 FP16 > Q8 > Q4，而 TG64 为 Q4 > Q8 > FP16。Q4 的生成吞吐在 Jetson 上为 FP16 的 **2.06 倍**，3090 上为 **1.85 倍**；Q8 对应为 **1.69 倍、1.52 倍**。图 2 展示同平台相对 FP16 的比值。

![图2：量化收益随推理阶段改变](../results/jetson_day1_20261130/quantization_gain.png)

**解释边界：**低位宽减少权重数据，Decode 对权重搬运敏感；Prefill 的矩阵计算规模、反量化和内核实现会共同影响速度。这是解释结果的机制线索，当前没有 profiler 数据，不能据此认定具体瓶颈，也不能把旧测试里的长文本排序推广到所有硬件或配置。Q4_K_M 是混合量化存储格式，不意味着全部运算都使用 INT4。

## 5. 内存、功耗和波动怎么看

下表来自**完整基准窗口**，包括启动前采样、加载、预热、PP、TG 和退出；不是某一阶段的独立测量。RAM/SWAP 按 tegrastats 原始 MB 标签记录。

| 模型 | 整机 RAM 峰值 / MB | SWAP 开始 → 峰值 / MB | VDD_IN 窗口均值 / W | GPU 温度开始 → 峰值 / °C |
|---|---:|---:|---:|---:|
| Q4_K_M | 4720 | 842 → 844 | 10.03 | 58.88 → 62.25 |
| Q8_0 | 5328 | 844 → 915 | 11.56 | 61.03 → 65.12 |
| FP16 | 6558 | 915 → 1302 | 11.95 | 63.59 → 67.31 |

图 3 使用近似的相对采样时间展示完整窗口。三个模型顺序执行，初始温度不同，不能把这些短曲线当作受控的散热对照或 20 分钟稳定性验证。

![图3：Jetson 完整基准窗口监控](../results/jetson_day1_20261130/jetson_monitoring.png)

- **整机 RAM 不等于模型独占内存。**桌面、其他进程、缓存和运行时都会参与；`CUDA0 model buffer`、`CUDA_Host`、模型文件大小也不是同一口径，不能简单相加作为物理占用。
- **测试前已有 swap。**FP16 窗口中 swap 占用进一步增加，表明内存条件需要关注，但没有换入换出速率记录，不能断言它导致了吞吐下降。下一阶段应检查后台负载和 swap 活动，不直接清缓存或扩大 swap 改写实验条件。
- **功率不是能量。**这里取 `VDD_IN` 的当前读数，而非斜杠后的累计均值；窗口均值不等于纯 Decode 功率。没有阶段时间对齐，本轮不计算 J/token，也不能据此证明端侧比 3090 更节能。15W 是模式名称，不能拿它代替实测功率。
- **首轮偏慢保留在统计中。**3090 的 FP16 PP128 首次约 7938 t/s，随后四次约 13251–13491 t/s；三档都呈现首轮 Prefill 偏慢，而 TG 相对稳定。默认预热不保证已进入稳态。图 4 和原始逐次 CSV 保留全部样本，不事后删首轮；原因尚未定位，必要时用一致的预热协议复测。

![图4：3090 重复测试波动](../results/jetson_day1_20261130/repetition_variability.png)

## 6. 排错记录与压缩背景的联系

| 现象 | 判断与处理 |
|---|---|
| `nvcc: command not found` | 编译器实际存在于 `/usr/local/cuda/bin`，补 PATH 后恢复；不直接认定 CUDA 未安装 |
| Git 访问旧代理失败，直连也断流 | 在 3090 导出固定提交源码，通过 ToDesk 传输；模型传输后校验 |
| `DownLoads/ToDesk` 不存在 | 实际为 `Downloads/ToDesk`，Linux 路径区分大小写；`cd` 成功后再继续操作 |
| CLI 拒绝 `-cnv` | 本机帮助没有该参数；删除它，使用实际支持的 `--single-turn` 和默认聊天模板 |
| `CUDA_Host` 缓冲出现在日志里 | 不能仅凭主机缓冲判断模型层落在 CPU，检查实际 `offloaded 29/29` 和后端日志 |

轨迹压缩中，我关心的不只是编码后的比特数，还包括解码开销、设备内存和端到端处理速度。这里延续相同思路：Q4 的存储更紧凑，但 Prefill 没有因此变快；Decode 则得到明显收益。**压缩率改善不等于所有执行阶段都加速，存储格式必须和实际访问、重建及执行方式一起评估。**这也与 Day15 的整数编码探索形成衔接：先估计收益边界，再判断额外处理是否值得，而不是为了沿用某种编码强行增加运行时复杂度。

## 7. 代码、原始数据与后续任务

今天的全部产物集中在 [results/jetson_day1_20261130/](../results/jetson_day1_20261130/)。

- [原始结果压缩包](../results/jetson_day1_20261130/raw_results.tar.gz)：含 Jetson 和 RTX 3090 两个子目录，保存本轮 JSON、加载日志、环境记录和 Jetson 监控，文件内容保持原样。
- [18 组性能汇总](../results/jetson_day1_20261130/benchmark_summary.csv)、[90 次测量](../results/jetson_day1_20261130/repetition_samples.csv)、[量化收益](../results/jetson_day1_20261130/quantization_gains.csv)。
- [302 条监控](../results/jetson_day1_20261130/jetson_telemetry_samples.csv)、[监控汇总](../results/jetson_day1_20261130/jetson_telemetry_summary.csv)、[校验与来源](../results/jetson_day1_20261130/validation.json)。
- Python 代码：[jetson_day1_analyze.py](../scripts/jetson_day1_analyze.py)。
