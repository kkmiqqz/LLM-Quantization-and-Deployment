# Jetson Day 02：CPU/GPU、KV Cache、功耗模式与持续运行验证

[前篇](Jetson_Day01_ARM部署与共同基准.md) · [总目录](README.md) · [后篇](Jetson_Day03_流式时延与前缀KV复用.md)

> 模型：Qwen2.5-1.5B-Instruct，Q4_K_M。平台：Jetson Orin NX 8GB。

## 一、实验内容与目的

Day 1 比较了 FP16、Q8、Q4，并选择 Q4 作为单序列生成的候选。Day 2 固定 Q4，进一步考察执行设备、历史长度、功耗模式和持续运行时间的影响。目的既是衡量性能，也是理解端侧部署中各项资源限制怎样影响推理。

| 对照 | 固定什么、改变什么 | 要回答的问题 |
|---|---|---|
| CPU/GPU | 固定模型与工作负载，改变执行设备 | GPU 对 Prefill 和 Decode 分别加速多少？ |
| 历史深度 | 固定新增 64 token，改变初始历史长度 | 历史积累怎样影响生成速度与 KV 内存？ |
| 功耗模式 | 固定模型与基准参数，比较 10W、15W、20W | 提高资源上限，能换来多少速度与实际功率变化？ |
| 持续运行 | 固定 20W、零初始历史 TG64，重复 160 次 | 短测得到的速度能否持续保持？ |

## 二、预备知识

### 2.1 历史 KV 与分配容量是两个概念

生成新 token 时，Attention 要使用已有历史的 Key、Value。历史更长，KV 数据和相关计算通常增加，但模型其他层仍有固定工作，因此历史翻倍不等于整步生成时间翻倍。

运行库会为 KV 预留一定容量。**已存入多少历史 token**与**预留了多少槽位**需要分开理解：预留空间可以尚未填满，分配容量还可能按实现要求对齐。权重采用 Q4，也不意味着 KV 自动变为 Q4；本实验保持 f16 KV。

### 2.2 功耗模式改变的是一组资源配置

频率可以先理解为硬件每秒推进的时钟节拍，常以MHz或GHz表示；并行计算资源数量则是另一个维度。EMC指内存控制器相关时钟，不能把它和GPU计算频率混成同一个参数。

Jetson 的功耗模式通过 CPU 在线核数、CPU/GPU 频率上限、内存控制器频率等设置限制运行资源。模式名中的 10W、15W、20W 不代表设备始终消耗这个功率。

TPC 是 GPU 内部的一组硬件资源；活跃 TPC 数量与时钟频率是不同维度。启用更多资源、同时使用较低频率的模式，也可能获得更高吞吐，不能仅比较 MHz 判断性能。

### 2.3 短测与持续运行回答不同问题

功率单位W表示能量消耗的速率，累计能量还需要结合持续时间。模式名和当前功率、测试窗口平均功率也不是同一个数；计算每token能耗还需要对齐推理工作量和功率采集窗口。

短测便于比较配置，持续运行则用于观察温度积累后是否出现性能衰减。温度升高不必然导致速度下降；应结合分段吞吐与运行状态判断。反过来，只有整体平均速度，也可能掩盖前快后慢的趋势。

## 三、实验设计与测量口径

### 3.1 共同设置

沿用 Day 1 的 PP128、PP512、TG64 以及 batch、线程和 KV 设置。三项分别测试，不作为一次完整请求的总耗时。

| 条件 | 设置 | 控制目的 |
|---|---|---|
| 模型 | 同一 Q4_K_M，约 1.54B 参数、934.69 MiB | 避免混入权重格式变化 |
| CPU 线程 | `-t 4` | 固定软件线程设置 |
| batch / microbatch | `-b 512 -ub 128` | 固定计算分块方式 |
| KV / Flash Attention | f16 K、V；`-fa off` | 固定缓存精度与 Attention 策略 |
| 执行设备 | CPU：`-ngl 0 -dev none`；GPU：`-ngl 99 -dev CUDA0` | 显式区分执行设备 |
| 历史实验 | 初始深度 0/512/1024/2048，均新增 64 token | 比较历史影响 |
| 重复次数 | 常规 5 次；持续测试 160 次；保留默认预热 | 同时报告均值与波动 |
| 系统监控 | tegrastats，采样间隔设为 500 ms | 记录内存、功率、温度及利用率 |

CPU/GPU 与历史深度对照在 15W 下完成。功耗模式实验比较三档，持续实验采用 20W。吞吐报告均值 ± 样本标准差；加速比按原始未舍入值计算。

### 3.2 本机三档模式的资源配置

下表来自开始前的时钟快照，表示配置上限，区别于运行中的实际频率。

| 模式 / ID | 在线 CPU 核数 | CPU 上限 | GPU 上限 | 活跃 GPU TPC | EMC 上限 |
|---|---:|---:|---:|---:|---:|
| 10W / 1 | 4 | 1190.4 MHz | 612 MHz | 2 | 2133 MHz |
| 15W / 2 | 4 | 1420.8 MHz | 612 MHz | 2 | 3199 MHz |
| 20W / 3 | 6 | 1497.6 MHz | 408 MHz | 4 | 3199 MHz |

三档均使用 4 个 CPU 线程。20W 启用更多 TPC，但 GPU 频率上限更低，说明模式变化是一组资源配置的变化，不是单一频率实验。程序版本显示 `build: unknown (0)`，本轮没有可核验的源码 commit 记录。

## 四、操作步骤与核心指令

### 4.1 CPU/GPU 对照

使用同一个 llama-bench 程序和 Q4 模型，分别指定执行设备：

```bash
cd "$HOME/qwen-jetson/llama.cpp"
result_dir="$HOME/qwen-jetson/results/day2_cpu_gpu"
mkdir -p "$result_dir"

# CPU 执行
./build/bin/llama-bench \
  -m "$HOME/qwen-jetson/models/qwen-q4.gguf" \
  -ngl 0 -dev none -t 4 \
  -b 512 -ub 128 -ctk f16 -ctv f16 -fa off \
  -p 128,512 -n 64 -r 5 \
  -o json -oe md > "$result_dir/q4_cpu.json"

# GPU 执行
./build/bin/llama-bench \
  -m "$HOME/qwen-jetson/models/qwen-q4.gguf" \
  -ngl 99 -dev CUDA0 -t 4 \
  -b 512 -ub 128 -ctk f16 -ctv f16 -fa off \
  -p 128,512 -n 64 -r 5 \
  -o json -oe md > "$result_dir/q4_gpu.json"
```

这里新增的 `-dev none` 表示不选择 GPU 设备，`-dev CUDA0` 指定 Orin GPU。即使程序包含 CUDA 后端，CPU 组仍可明确选择 CPU 执行。`-o json` 将逐次结果写入 JSON，`-oe md` 同时在终端显示表格。

### 4.2 不同历史深度的生成测试

```bash
cd "$HOME/qwen-jetson/llama.cpp"
result_dir="$HOME/qwen-jetson/results/day2_context"
mkdir -p "$result_dir"

./build/bin/llama-bench \
  -m "$HOME/qwen-jetson/models/qwen-q4.gguf" \
  -ngl 99 -dev CUDA0 -t 4 \
  -b 512 -ub 128 -ctk f16 -ctv f16 -fa off \
  -p 0 -n 64 -d 0,512,1024,2048 -r 5 -v \
  -o json -oe md \
  > "$result_dir/q4_depth.json" \
  2> "$result_dir/q4_depth.log"
```

本项的新参数是 `-d`：先填充相应长度的历史 KV，再测新增 token 的生成。`-p 0` 关闭独立 Prefill 测试，历史仍由 `-d` 建立；`-n 64` 保持各组新增工作量一致。`-v` 输出详细日志，用于查看 KV 缓冲区大小与已分配槽位。

与单独增大上下文容量相比，`-d` 实际填入了历史状态，因而能够观察“带着已有历史继续生成”的执行表现。

### 4.3 功耗模式与同步监控

本机模式 ID 为 10W=1、15W=2、20W=3。以 10W 为例，模式与时钟查询命令为：

```bash
sudo nvpmodel -m 1
sudo nvpmodel -q
sudo jetson_clocks --show
```

`-m` 后面是模式 ID，不是瓦数；`-q` 查询当前模式。`jetson_clocks --show` 只显示设置，区别于不带参数时的锁频操作。涉及 GPU 资源配置变化的模式切换，可能需要重启后生效，以系统提示和切换后的状态为准。

各模式使用相同的基准与监控方式，下面以已生效的 10W 为例：

```bash
(
cd "$HOME/qwen-jetson/llama.cpp" || exit 1
mode_watts=10
result_dir="$HOME/qwen-jetson/results/day2_power_${mode_watts}w_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$result_dir"

sudo nvpmodel -q > "$result_dir/power_mode.txt" || exit 1
sudo jetson_clocks --show > "$result_dir/clocks_before.txt" || exit 1

tegrastats --interval 500 \
  --logfile "$result_dir/tegrastats.log" \
  2> "$result_dir/tegrastats_error.log" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null; wait "$monitor_pid" 2>/dev/null' EXIT
sleep 1

./build/bin/llama-bench \
  -m "$HOME/qwen-jetson/models/qwen-q4.gguf" \
  -ngl 99 -dev CUDA0 -t 4 \
  -b 512 -ub 128 -ctk f16 -ctv f16 -fa off \
  -p 128,512 -n 64 -d 0 -r 5 \
  -o json -oe md \
  > "$result_dir/q4_bench.json" \
  2> "$result_dir/q4_bench.log"
)
```

`--interval 500` 指采样间隔为 500 ms，`--logfile` 保存监控记录；后台运行使采样与基准同时进行，`trap` 在本轮结束时关闭该监控进程。`mode_watts` 只用于目录命名，不会切换功耗模式。15W、20W 采用对应模式，保持模型、线程、输入长度与重复次数一致。

### 4.4 持续运行测试

20W 下沿用上一项的同步监控方式，将基准负载改为：

```bash
./build/bin/llama-bench \
  -m "$HOME/qwen-jetson/models/qwen-q4.gguf" \
  -ngl 99 -dev CUDA0 -t 4 \
  -b 512 -ub 128 -ctk f16 -ctv f16 -fa off \
  -p 0 -n 64 -d 0 -r 160
```

`-r 160` 表示重复执行同一个 TG64 测试 160 次，每次从零初始历史开始。固定每次的历史与输出长度，能够避免“越测历史越长”的影响，让持续时间、温度与性能变化更容易解释；它不是一次生成 10,240 token 的长回答。

## 五、结果与分析

### 5.1 CPU/GPU：输入处理与生成的加速幅度不同

同一 Q4 模型、4 个 CPU 线程、其余参数一致，分别选择 CPU 与 GPU 执行。两组均在当时的 15W 状态下完成。

| 测试 | CPU（tok/s） | GPU（tok/s） | GPU/CPU |
|---|---:|---:|---:|
| PP128 | 20.94 ± 0.17 | 515.36 ± 21.57 | **24.62×** |
| PP512 | 20.83 ± 0.14 | 514.41 ± 4.03 | **24.70×** |
| TG64 | 2.73 ± 0.04 | 12.74 ± 0.03 | **4.66×** |

图 1 展示各阶段结果。GPU 对 Prefill 的收益约为 25 倍，对单序列 Decode 约为 4.7 倍。固定模型格式后，这次比较的是执行设备变化，与 Day 1 的权重量化对照分开解释。

![图1：Q4 的 CPU/GPU 吞吐与加速比](../results/jetson_day2_20261201/cpu_gpu_comparison.png)

按吞吐倒数估算，处理 512 个输入 token 的时间约从 24.58 s 降至 1.00 s；生成阶段每 token 平均执行时间约从 366 ms 降至 78.5 ms。这些不是端到端首 token 延迟。

PP128 与 PP512 的 tok/s 接近，与两者使用相同 ub=128 的分块计算粒度相容；输入更长仍需处理更多块，不能理解成总耗时不变。Prefill 与 Decode 的矩阵规模、并行和数据复用方式不同，也使加速比不同，但本次没有 profiling，不定位唯一硬件瓶颈。

CPU 组虽然日志仍列出 CUDA 后端，但 JSON 明确为 `devices=none、n_gpu_layers=0`，不能只凭 backend 列判断用了 GPU。此对照的 CPU 配置为 4 线程，不代表 CPU 独立调优后的最高性能。

### 5.2 历史深度：生成速度与 KV 分配

固定 GPU、15W，每次生成 64 token；只改变初始历史深度。

| 初始历史 token | TG64（tok/s） | 相对零历史的吞吐下降 | 已分配槽位 | KV 分配量 |
|---:|---:|---:|---:|---:|
| 0 | 12.72 ± 0.05 | 基准 | 256 | 7 MiB |
| 512 | 12.72 ± 0.05 | 约 0% | 768 | 21 MiB |
| 1024 | 12.38 ± 0.02 | 2.65% | 1280 | 35 MiB |
| 2048 | 12.13 ± 0.03 | **4.67%** | 2304 | 63 MiB |

图 2 同时展示速度变化与分配容量。到 2048-token 历史时，生成吞吐只下降约 4.7%；这说明在本次已测范围内影响较小，不推广到更长历史、不同 KV 精度或并发场景。

![图2：初始历史深度对生成吞吐和 KV 分配的影响](../results/jetson_day2_20261201/context_depth_kv.png)

#### 历史长度与单步生成开销

生成需要使用已有 KV，历史增加会增加 Attention 相关工作；但每步还有模型其他层的计算与数据访问，所以历史翻倍不等于整步生成耗时翻倍。本次观测支持这个解释方向，没有直接测量各算子的耗时占比。

本轮 KV 容量随历史深度一同变化，结果反映这套运行配置下的总体表现。

#### 用模型参数核算 KV

详细日志给出：28 层、2 个 KV heads、K/V 的 head dimension 均为 128，存储均为 f16（2 B）。单序列每个 KV 槽位所需字节为：

$$
m_{\mathrm{slot}}
=2\times L\times H_{\mathrm{KV}}\times d_h\times b
=2\times28\times2\times128\times2
=28{,}672\ \mathrm{B}=28\ \mathrm{KiB}.
$$

第一个 2 对应 K 与 V，$L$ 为层数，$H_{\mathrm{KV}}$ 为 KV head 数，$d_h$ 为每个 head 的维度，$b$ 为每个元素的字节数。因此本配置：

$$
M_{\mathrm{KV,allocated}}=N_{\mathrm{allocated}}\times28\ \mathrm{KiB}.
$$

这与四组分配日志完全吻合。要区分：

- **有效历史**：已填入多少 token 的 KV。2048-token 历史对应的 K/V 数据按公式约为 56 MiB。
- **分配容量**：运行库为历史和后续生成预留的槽位。本轮 2048 历史加 64 输出，按实现对齐后分配 2304 槽位，实际缓冲区为 63 MiB。

零历史仍分配 7 MiB，是因为运行库预留了 256 个槽位。本轮四档分配容量均对齐为 256 的倍数；具体对齐方式取决于运行库实现。Q4 是权重格式，KV 依然是 f16。

### 5.3 功耗模式：速度、功率与资源配置的权衡

| 模式 | PP128（tok/s） | PP512（tok/s） | TG64（tok/s） |
|---|---:|---:|---:|
| 10W | 507.11 ± 34.81 | 512.91 ± 4.82 | 12.71 ± 0.02 |
| 15W | 510.77 ± 22.56 | 515.20 ± 2.23 | 12.73 ± 0.02 |
| 20W | 594.11 ± 26.75 | 618.29 ± 4.98 | **17.28 ± 0.74** |

10W→15W 的三项均值只提升约 0.72%、0.45%、0.17%，本轮表现非常接近。10W→20W 的 PP512、TG64 分别提升约 **20.5%、36.0%**；15W→20W 的 TG64 提升约 **35.7%**。

较高模式并不保证每一档都带来明显收益。本工作负载中，10W 与 15W 的 GPU 资源设置相同，CPU/EMC 上限的差异没有转化为明显吞吐差异；20W 整套配置更快。但没有逐项硬件消融，不能把全部收益归因于 TPC 数量或某一个频率。

图 3 将吞吐与观测功率分开显示。

![图3：三档功耗模式的吞吐与全窗口模块功率](../results/jetson_day2_20261201/power_modes.png)

#### 实际功率、温度与内存状态

以下为加载、预热、PP、TG 与退出附近的完整监控窗口。功率均值取每条记录斜线前的当前读数再求平均，不是把每行斜线后的累积平均值再次平均。

| 模式 | VDD_IN 均值 / 峰值 W | GPU 开始→结束 / 峰值 °C | CPU 峰值 °C | 整机 RAM 开始 / 峰值 MB | swap 开始→结束 MB |
|---|---|---|---:|---|---|
| 10W | 9.37 / 9.890 | 54.81→57.62 / 58.41 | 60.34 | 2844 / 4459 | 0→0 |
| 15W | 9.94 / 10.395 | 54.69→57.97 / 58.44 | 60.47 | 3847 / 4541 | 806→806 |
| 20W | 12.72 / 14.641 | 58.19→62.22 / 63.31 | 65.97 | 2439 / 4113 | 0→0 |

本轮 10W 与 15W 速度几乎相同，10W 的窗口平均功率低约 **5.7%**，可作为偏低功率部署的候选；20W 则是当前更重视速度时的候选。

比较时还需考虑系统起点：三档按 15W、20W、10W 的顺序完成，初始温度、RAM 与 swap 不同。15W 的 swap 占用从开始到结束均为 806 MB，不能仅凭占用量推断正在换页；20W 的整机 RAM 峰值较低，也不说明模型本身更省内存。

由于功率窗口混合了加载、预热、PP 和 TG，本结果用于描述运行状态，不能把窗口平均功率直接除以 TG 吞吐，作为精确的生成每 token 能耗。

`VDD_IN` 表示模块输入功率，区别于插座功率；`VDD_CPU_GPU_CV` 是 CPU/GPU/CV 合并功率轨，不能当作 GPU 独占功率。各功率轨也不能任意相加代替总功率。

### 5.4 持续运行：温度升高后，吞吐是否下降？

保持 20W 与相同 Q4 GPU 参数，关闭独立 PP，只测 `-p 0 -n 64 -d 0 -r 160`。每次重新从零初始历史做 64-token 生成，共 160 次；不是一次生成 10,240 token 的长回答，也不是多用户服务压测。

整体为 **18.20 ± 0.18 tok/s**，CV 约 **0.99%**。逐次计时生成耗时之和为 **562.8 s**（约 9 分 23 秒）；监控首末记录覆盖约 565 s。监控记录为 1109 条，不能用“记录数×0.5”代替精确墙钟时长，因为采样会有调度开销，日志时间戳还只有秒级分辨率。

| 重复区间 | 吞吐均值 ± 标准差（tok/s） |
|---|---:|
| 第 1～40 次 | 18.27 ± 0.23 |
| 第 41～80 次 | 18.16 ± 0.18 |
| 第 81～120 次 | 18.17 ± 0.13 |
| 第 121～160 次 | 18.18 ± 0.15 |

末段比首段低约 **0.47%**，后三段基本持平。与此同时：

| 监控项 | 结果 |
|---|---|
| GPU 温度 | 58.72→71.62°C，峰值 71.97°C |
| CPU 温度 | 62.59→74.25°C，峰值 74.72°C |
| 模块输入功率 | 全窗口均值 14.80 W，峰值 15.146 W |
| 整机 RAM | 3579→4066 MB，峰值 4068 MB |
| swap | 全程观测值为 0 MB |

图 4 展示逐次吞吐、温度和功率。温度先升高、后段趋缓，而吞吐没有持续下降。可表述为：**在本次负载与约 9.4 分钟范围内，未观察到明显持续性能衰减。**

![图4：20W 持续运行的吞吐、温度与模块功率](../results/jetson_day2_20261201/sustained_stability.png)

吞吐横轴使用累计计时生成时间，监控横轴使用日志墙钟时间，二者没有精确对齐到每次重复或算子边界，不用于宣称某次速度变化由某个瞬时温度导致。

本轮 tegrastats 的 `GR3D_FREQ 99%` 表示 GPU 利用率，不是 99 MHz。日志没有实际 GPU/EMC 频率，因此能够判断吞吐是否持续下降，尚不能确认全程是否发生频率调整。

持续窗口主要是重复 TG，短测则混合加载、PP 和 TG，所以 14.80 W 与短测 12.72 W 分开理解。持续均值高于短测的 17.28 tok/s，也可能受到启动和运行状态影响，不能仅归因于预热。

## 六、实验结论与适用边界

同一量化模型的表现，取决于执行设备、历史状态与设备资源配置，而不只取决于模型文件大小。本日结果形成以下判断：

| 部署关注点 | 实验支持的判断 | 适用范围 |
|---|---|---|
| 执行设备 | 同一 Q4 使用 GPU 后，Prefill 约加速 25 倍，Decode 约加速 4.7 倍 | 当前 15W、4 CPU 线程对照，不是 CPU 调优上限 |
| 历史与内存 | f16 KV 为 28 KiB/槽位；2048-token 历史下生成吞吐下降约 4.7% | 当前单序列与已测历史长度，注意分配容量的对齐 |
| 较低功率 | 10W 与 15W 速度接近，10W 的窗口平均功率较低 | 可作为当前工作负载的候选，不等于严格能效最优 |
| 较高生成速度 | 20W 短测约 17.28 tok/s，持续测试约 18.20 tok/s | 两次窗口和启动状态不同，分别报告 |
| 持续表现 | 温度升高后，末段比首段吞吐仅低约 0.47% | 本次约 9.4 分钟内未观察到明显持续性能衰减 |

这些指标描述合成基准下的推理执行能力。真实应用还包含输入分词、请求处理、采样与输出传输，不能把 benchmark 的 tok/s 直接当作完整服务响应体验。

## 七、数据与代码

- [原始结果包](../results/jetson_day2_20261201/raw_results.tar.gz)、[原始记录](../results/jetson_day2_20261201/raw/)。
- [基准汇总](../results/jetson_day2_20261201/benchmark_summary.csv)、[逐次测量](../results/jetson_day2_20261201/repetition_samples.csv)、[CPU/GPU 加速比](../results/jetson_day2_20261201/cpu_gpu_speedup.csv)。
- [历史深度与 KV](../results/jetson_day2_20261201/context_kv_summary.csv)、[功耗模式配置](../results/jetson_day2_20261201/mode_clocks.csv)。
- [监控明细](../results/jetson_day2_20261201/telemetry_samples.csv)、[监控汇总](../results/jetson_day2_20261201/telemetry_summary.csv)、[持续运行分段统计](../results/jetson_day2_20261201/sustained_segments.csv)。
- [数据分析与绘图代码](../scripts/jetson_day2_analyze.py)、[实验执行代码](../scripts/jetson_day2_run.sh)。

参考：[llama-bench 测试定义](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)、[NVIDIA tegrastats 字段说明](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)、[NVIDIA 功耗模式与时钟控制](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)。
