<div align="center">

<h1>🚀 Qwen2.5-1.5B 量化与 Jetson 真机部署</h1>

<p><b>从 RTX 3090 到 Jetson Orin NX 8GB：测清量化收益，跑通板端服务，验证输出质量</b></p>

<p>
  <img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-blue">
  <img alt="Qwen2.5-1.5B" src="https://img.shields.io/badge/Model-Qwen2.5--1.5B-orange">
  <img alt="RTX 3090 and Jetson Orin NX" src="https://img.shields.io/badge/Hardware-RTX%203090%20%2B%20Jetson%20Orin%20NX-317873">
</p>

<p><a href="#project-review">🏆 项目亮点</a> · <a href="#weight-coding">📦 权重编码</a> · <a href="#learn">🧪 动手指南</a> · <a href="notes/README.md">📚 21 篇实验笔记</a></p>

</div>

**把模型权重压到 4 位，生成快了一倍，为什么输入处理反而慢了？** 本项目用同源 Qwen2.5-1.5B-Instruct，在两种设备上分开测量输入处理和逐 token 生成，再把模型放进本机 HTTP 服务，验证首段正文延迟、持续运行和输出质量。主线是 **GGUF / llama.cpp 端侧部署**，并用 **AWQ / vLLM** 和 **ONNX Runtime CUDA** 检验不同推理路径的收益与限制。项目还把轨迹压缩中的「量化后再编码」思路用到真实权重，评估低位宽表示之外还有多少存储空间可省。

<a name="project-review"></a>

## 🏆 项目亮点

| 实验 | 主要结果 | 测量条件与记录 |
| --- | --- | --- |
| **板端量化** | 单序列生成 **6.26 → 12.90 token/s（2.06×）**；同轮 512-token 输入处理 **772.54 → 524.99 token/s**。Q4 改善了生成阶段，输入处理则是 FP16 更快。 | Jetson 15W，FP16 → Q4_K_M，同配置不同权重；[共同基准 CSV](results/jetson_day1_20261130/benchmark_summary.csv) |
| **前缀复用** | 首段正文 **535.48 → 85.70 ms（−84%）**，完整响应 **2.49 → 2.04 s（−18%）**。 | Jetson 20W、Q4、单槽；相同 285-token 提示复用 284 token；[逐次记录](results/jetson_day3_20261202/analysis_summary.json) |
| **持续服务** | 约 **20 分钟，599/599 次请求成功**；首段正文 P95 **135.32 ms**，完整响应 P95 **2.037 s**。 | Jetson 20W，固定短提示、串行请求、未命中前缀；[服务记录与图](notes/Jetson_Day04_持续服务与ORT部署.md) |
| **功耗与速度** | 10W → 20W 模式，Q4 生成吞吐 **12.71 → 17.28 token/s（+36.0%）**，全窗口模块平均输入功率 **9.37 → 12.72 W**。 | 同一 Jetson GPU 基准，模块功率窗口包含加载与预热；[功耗、温度与内存](notes/Jetson_Day02_设备对照与功耗模式.md) |
| **板端 ONNX** | ORT 图优化开启后，FP16 Decode **5.76 → 6.90 token/s（+19.8%）**；与源模型在 **8 条固定用例**中输出 token 一致。 | Jetson CUDA、严格归一化配置；[性能对照](notes/Jetson_Day05_ORT调优与长输入资源.md) · [同源对照](notes/Jetson_Day06_KV容量与质量验收.md) |
| **权重编码** | 全量 **197 个 Q8_0 张量**采用分块 Huffman 的估算收益为 **3.36%（52.60 MiB）**；定长索引＋例外流在全部张量上都产生膨胀。 | 按 4096 个整数分块并计入索引等开销；[下文：编码分析](#weight-coding) |

**图 1｜量化对输入处理与生成的影响。** 虚线是各设备自己的 FP16 基线；PP128 / PP512 测输入处理，TG64 独立测生成。两台设备都出现“Q4 生成更快、同轮输入处理更慢”，具体吞吐见[共同基准](notes/Jetson_Day01_ARM部署与共同基准.md)。

![Jetson 与 RTX 3090 的 Q8 和 Q4 生成吞吐高于各自 FP16 基线，输入处理吞吐低于基线](results/jetson_day1_20261130/quantization_gain.png)

**图 2｜前缀复用对请求时延的影响。** 对照橙、绿两组：首段正文显著提前，服务端生成速度仍约 14.3 token/s。散点是各组 5 次正式请求，误差线为样本标准差。这里测的是客户端收到首段非空正文的时间。[实验设计与原始输出](notes/Jetson_Day03_流式时延与前缀KV复用.md)

![Jetson 的三个请求配置对比：前缀复用后首段正文从 535.48 降到 85.70 毫秒，逐 token 生成速度基本不变](results/jetson_day3_20261202/service_comparison.png)

## 🔬 核心贡献｜我做了什么

- **低位宽模型与跨架构部署。** 从 Hugging Face 权重转换 FP16 GGUF，再从同一份权重生成 Q8_0、Q4_K_M。使用 CMake 在 RTX 3090（x86_64）和 Jetson（ARM64）分别构建 llama.cpp CUDA 后端，共同基准的加载日志显示，三档精度均有 **29/29 层卸载到 GPU**。Q4 模型文件约 **940 MiB**；运行时另外测量 KV 和整机内存，不把权重文件大小当成部署内存。[GGUF 转换与量化](notes/Day07_GGUF量化与生成检查.md) · [ARM64 构建与共同基准](notes/Jetson_Day01_ARM部署与共同基准.md)
- **性能基准与参数调优。** 将 Prefill 与 Decode 分开计时，保存原始样本和配置，用 Python 汇总。固定 512-token 输入，扫描微批次并交换模型测量顺序：RTX 3090 上的 Q8 Prefill 相对 FP16，从微批次 128 时 **慢约 14.8%**，变成 512 时 **快约 11.4%**。vLLM 则逐项对照单请求和 4 请求批量生成，预热后重复测量，以实际输出 token 数计吞吐。[llama.cpp 微批次](notes/Day08_Prefill_Decode与微批次基准.md) · [vLLM 基准脚本](scripts/day11_vllm_bench.py)
- **HTTP 服务与资源预算。** 搭建板端流式服务，客户端分别记录首段正文、完整响应和尾时延；固定提示切换前缀复用，并从服务端返回核对命中的 token 数。使用 `tegrastats`、RSS 和 `/proc/vmstat` 观察功率、温度、内存及换页。把理论 KV 字节数对照引擎日志：单槽预分配 512 / 2048 / 4096 token 时，FP16 KV 为 **14 / 56 / 112 MiB**。[流式测量](notes/Jetson_Day03_流式时延与前缀KV复用.md) · [持续运行与监控](notes/Jetson_Day04_持续服务与ORT部署.md) · [KV 容量核对](notes/Jetson_Day06_KV容量与质量验收.md)
- **AWQ 加载与内核对照。** AWQ 能加载却只输出 `!`。沿**首步 logits 全零**追到共享权重加载：检查点只保留了被当前 vLLM 跳过的 `lm_head.weight`。在副本中将它映射到 `model.embed_tokens.weight`，哈希校验权重未变，三道算术题恢复正确。随后比较原始 AWQ、Marlin 和 CUDA Graph 路径；Marlin 重复生成出现不一致，正式性能结果采用原始 AWQ。AWQ 的磁盘权重文件比源权重小 **62.8%**；在相同显存预算下，可分配的 GPU KV 块从 **14,504 增至 18,874**，但单请求端到端输出吞吐从 **82.38 降到 73.68 token/s**。[加载排错](notes/Day10_AWQ量化与共享权重加载.md) · [性能对照](notes/Day11_vLLM批量生成与性能评估.md) · [重复性测试](notes/Day12_vLLM内核与生成稳定性.md)
- **ONNX 导出、CUDA 检查与质量评估。** 将 FP16 模型导出为 ONNX，在 Jetson 安装匹配的 ARM64 依赖。先用小算子检查 CUDA，再用完整模型的算子记录确认主要 MatMul 和 Attention 在 GPU 上执行。针对模型原样复述输入的问题，对照导出配置补齐严格归一化选项，并逐 token 核对 HF 参考输出。另用同语料 PPL 和固定指令检查量化代价：Q4 的 HTTP 验收 **10/10 次调用成功，8 项自动要求通过 5 项**。[ONNX 导出](notes/Day13_ONNX导出与模型接口.md) · [板端排错](notes/Jetson_Day04_持续服务与ORT部署.md) · [质量评估](notes/Jetson_Day06_KV容量与质量验收.md)

<a name="weight-coding"></a>

## 📦 从数据压缩到权重编码

在我的研究数据压缩中，我就在浮点数量化之后进一步对整数做无损编码来进一步提高压缩率。把这个思路用到模型上，首先要问：**Q8_0 的整数分布还剩多少冗余，省下的空间值不值得为解码付出代价？** 时序浮点数中常见的小残差分布不能直接套用到权重，所以先解析 GGUF 块布局，分开统计 INT8 整数与 FP16 尺度，再按各张量的真实频率比较两种编码。全量扫描覆盖 **197 个 Q8_0 张量、约 15.44 亿个整数**。

| 编码方案 | 怎么算成本 | 得到了什么 |
| --- | --- | --- |
| **定长索引＋例外流** | 每个整数写 $b$ 位索引，例外再写 8 位；例外比例为 $p$ 时，平均代价为 $b+8p$ bit。7 位索引要求例外率低于 12.5% 才可能省空间。 | 即使还没算查找表，197 个张量的最佳候选也都超过原始 **8 bit/整数**。 |
| **静态 Huffman＋独立分块** | 按每张量频率构建码表，比较连续码流和 4096 整数分块；保留尺度，计入码表、记录头、字节填充和每块 16 B 索引。 | 全量加权平均 **7.6818 bit/整数**，距零阶熵 **7.6583** 只差 **0.0235 bit**；计入上述开销后估计节省 **3.36%**。 |

分块能为并行解码提供独立起点，也会增加索引。在首块七个张量上，分块把空间收益从 **3.63% 降到 3.25%**。考虑到收益只有几个百分点，在线推理保留 GGUF 原格式，暂不引入额外的 GPU 解码。这里估算的是所选 Q8_0 数据的编码空间，尚未生成完整压缩文件，也未测解码速度。

[Day 15：方法与成本分析](notes/Day15_Q8权重无损编码分析.md) · [定长方案脚本](scripts/q8_codec_probe.py) · [Huffman 脚本](scripts/q8_huffman_probe.py) · [全量逐张量 CSV](results/q8_huffman_all_4096.csv)

<a name="learn"></a>

## 🧪 动手指南

**从手算一次注意力，到部署自己的量化模型。** 只有 CPU 也能做注意力和量化小实验；有 NVIDIA GPU，可以继续对比三档 GGUF；有 Jetson，还能把模型跑成本机 HTTP 服务。每条路线都有运行命令和对应的实验记录。

### 🗺️ 学习路线

| 路线 | 实验笔记 | 实践产出 |
| --- | --- | --- |
| **CPU 起步：搞懂 token、注意力与量化** | [Day 01：模型和张量](notes/Day01_模型与张量基础.md) · [Day 02：手算注意力](notes/Day02_Transformer与因果注意力.md) · [Day 05：手算量化](notes/Day05_对称与非对称量化.md) | 一张注意力权重表、一组可解释的重建误差 |
| **GPU 实战：测出量化的速度和质量** | [Day 06：编译与转换](notes/Day06_llama_cpp编译与GGUF转换.md) → [Day 07：生成 Q8/Q4](notes/Day07_GGUF量化与生成检查.md) → [Day 08：速度](notes/Day08_Prefill_Decode与微批次基准.md) · [Day 09：质量](notes/Day09_PPL与结构化输出评估.md) | 三档模型、分阶段基准和质量记录 |
| **ARM 真机：从板端生成到 HTTP 服务** | [Jetson Day 01：原生构建](notes/Jetson_Day01_ARM部署与共同基准.md) → [Day 02：功耗和持续运行](notes/Jetson_Day02_设备对照与功耗模式.md) → [Day 03：流式服务](notes/Jetson_Day03_流式时延与前缀KV复用.md) · [Day 04：稳定性](notes/Jetson_Day04_持续服务与ORT部署.md) | 一次本机请求、前缀复用对照和设备监控 |
| **进阶：看懂推理框架与压缩边界** | [AWQ / vLLM](notes/Day10_AWQ量化与共享权重加载.md) · [ONNX 导出](notes/Day13_ONNX导出与模型接口.md) · [Q8 权重的 Huffman 成本分析](notes/Day15_Q8权重无损编码分析.md) | 一次权重加载排错，或一份计入索引开销的存储估算 |

👉 **[打开全部 21 篇笔记、Transformer 动画和原始资料](notes/README.md)**

### ⚡ 快速开始

从 GitHub 的 **Code** 菜单克隆项目，在仓库根目录执行。以下以 **Linux / Bash / Python 3.10** 为例。

<details>
<summary><b>没有 GPU：运行注意力与量化小实验</b></summary>

```bash
python3.10 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4
python scripts/day02_attention.py
python scripts/day05_toy_quant.py
```

不需要模型文件。看注意力矩阵中被屏蔽位置的权重是否为零，再看同一种量化规则遇到离群值时，重建误差怎样变化。

</details>

<details>
<summary><b>有 NVIDIA GPU：从本地模型到第一次 GGUF 基准</b></summary>

1. 检查 `nvidia-smi` 和 `nvcc --version`。准备 [Qwen2.5-1.5B-Instruct 源模型](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)，将项目的 `models/qwen-hf` 指向它。如需从 PyTorch 开始核对输出，在独立 HF 环境安装下列依赖，再运行 [Day 01 的生成脚本](notes/Day01_模型与张量基础.md)。
2. 先按 [Day 06](notes/Day06_llama_cpp编译与GGUF转换.md) 编译固定版本的 llama.cpp 并转出 FP16 GGUF，再按 [Day 07](notes/Day07_GGUF量化与生成检查.md) 从同一份 FP16 文件生成 Q8、Q4。笔记中的服务器绝对路径需改成自己的路径。
3. 第一次对照可直接跑下方 GGUF 基准。将 `MODEL_DIR` 改成 GGUF 所在目录；更多设置和绘图见 [Day 08](notes/Day08_Prefill_Decode与微批次基准.md)。

```bash
# 可选：在 RTX 3090 上先跑 HF 中文生成
python3.10 -m venv .venv-hf
source .venv-hf/bin/activate
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install transformers==4.51.3 accelerate==0.34.2 numpy==1.26.4
python scripts/day01_hf.py
```

```bash
# 已生成 GGUF 后，测输入处理与生成
MODEL_DIR="$PWD/models"
./llama.cpp/build/bin/llama-bench \
  -m "$MODEL_DIR/qwen-f16.gguf" -m "$MODEL_DIR/qwen-q4.gguf" \
  -ngl 99 -t 4 -b 512 -ub 128 -ctk f16 -ctv f16 -fa off \
  -p 128,512 -n 64 -r 5
```

HF、GGUF 转换、旧版 vLLM 与 ONNX 导出建议分环境。测试结果另存新文件，并记录模型、精度、软件版本及实际执行设备。

</details>

<details>
<summary><b>有 Jetson：验证板端执行和本机服务</b></summary>

1. 复制 GGUF 权重，在板端原生编译 CUDA 版 llama.cpp；按 [Jetson Day 01](notes/Jetson_Day01_ARM部署与共同基准.md) 核对 GPU 卸载和共同基准。项目设备为 Orin NX 8GB、JetPack 6.2.3、CUDA 12.6；功耗模式以自己的板卡配置为准。
2. 按 [Jetson Day 03](notes/Jetson_Day03_流式时延与前缀KV复用.md) 启动 `127.0.0.1:8080` 的服务并完成第一条请求，再对照未命中与前缀复用的日志。

```bash
curl --noproxy '*' --fail --silent --show-error --max-time 5 \
  http://127.0.0.1:8080/health
```

继续尝试 ORT 时，按 [Jetson Day 04](notes/Jetson_Day04_持续服务与ORT部署.md) 准备匹配的 ARM64 wheel，并复制完整 ONNX 目录（含外部权重与分词器）。

</details>

---

[实验脚本](scripts/) · [固定输入](data/) · [原始数据与图表](results/) · [学习笔记](notes/README.md)  
模型权重、推理引擎源码和驱动按各篇说明获取，不随仓库分发。

<div align="center">
<b>想动手，就 Fork 后只改一个变量：微批次、前缀复用或功耗模式，看看你的设备会给出什么答案。</b><br>
如果这套笔记帮你少踩一个坑，欢迎点个 ⭐ Star，之后回来接着做。
</div>
