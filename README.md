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

**权重量化到了板端，哪一段会变快？** 本项目在 RTX 3090 和 Jetson 上，用同源 Qwen2.5-1.5B-Instruct 对照输入处理（Prefill）和逐 token 生成（Decode），再通过本机 HTTP 服务测量用户收到正文的等待时间。主线是 **GGUF / llama.cpp 端侧部署**，另用 **AWQ / vLLM** 和 **ONNX Runtime CUDA** 做加载排错、性能对照和输出验证。项目还把数据压缩中的「量化后再编码」思路用到真实模型权重上，估算低位宽表示之外还能省多少空间。

<a name="project-review"></a>

## 🏆 项目亮点

| 实验 | 测到了什么 | 条件与记录 |
| --- | --- | --- |
| **Jetson 权重量化对照** | FP16 换为 Q4_K_M：单序列生成吞吐 **6.26 → 12.90 token/s（2.06×）**，512-token 输入处理吞吐 **772.54 → 524.99 token/s（−32%）**。 | Orin NX 8GB、15W；权重格式不同，KV 均为 FP16，微批次均为 128。[三档量化吞吐原始汇总](results/jetson_day1_20261130/benchmark_summary.csv) |
| **跨请求 KV 前缀复用** | 平均首段正文延迟 **535.48 → 85.70 ms（−84%）**，平均完整响应时间 **2.49 → 2.04 s（−18%）**。 | Jetson 20W、Q4_K_M、单槽；同一 285-token 提示，复用 **0 → 284** 个 token。[有无复用的请求对照](results/jetson_day3_20261202/comparison.csv) |
| **HTTP 持续服务** | 约 **20 分钟，599/599 次请求成功**；首段正文延迟 P95 **135.32 ms**，完整响应时间 P95 **2.037 s**。 | Jetson 20W、固定短提示、串行请求，未复用前缀 KV。[持续服务的响应分布与日志](notes/Jetson_Day04_持续服务与ORT部署.md) |
| **功耗模式对照** | 10W → 20W 模式：Q4_K_M 生成吞吐 **12.71 → 17.28 token/s（+36.0%）**，全窗口模块平均输入功率 **9.37 → 12.72 W**。 | 同一 Jetson 的 GPU 基准；功率窗口覆盖加载、预热和推理。[三档功耗模式的吞吐与功率](notes/Jetson_Day02_设备对照与功耗模式.md) |
| **Jetson ONNX 推理** | ORT 图优化 OFF → ALL 后，FP16 Decode **5.76 → 6.90 token/s（+19.8%）**；另有 **8 条固定用例**的输出 token ID 序列与 HF 参考一致。 | Jetson CUDA，启用严格归一化。[ORT 图优化性能对照](notes/Jetson_Day05_ORT调优与长输入资源.md) · [与 HF 的输出对照](notes/Jetson_Day06_KV容量与质量验收.md) |
| **Q8_0 权重的二次编码** | 197 个 Q8_0 张量采用分块 Huffman，**估算可节省这部分数据的 3.36%（52.60 MiB）**；所测定长索引＋例外流全部膨胀。 | 每 4096 个整数一块，保留尺度并计入码表、索引等开销。[两种编码的成本比较](#weight-coding) |

**图 1｜两台设备上的量化吞吐对照。** 虚线是各设备的 FP16 基线，微批次上限固定为 **128**。`PP128 / PP512` 分别处理 128 / 512 个输入 token，`TG64` 单独测生成 64 个 token。本轮两台设备的 Q4_K_M 均表现为**输入处理更慢、生成更快**。实验设置、各档绝对吞吐及分析见[量化收益的跨平台验证实验](notes/Jetson_Day01_ARM部署与共同基准.md)。

![固定微批次 128 时，Jetson 和 RTX 3090 的量化模型输入处理吞吐低于各自的 FP16 基线，生成吞吐高于各自的基线](results/jetson_day1_20261130/quantization_gain.png)

**图 2｜跨请求 KV 前缀复用减少了哪段等待？** 比较同一长提示的两组：命中前缀后，首段正文更早到达，完整响应也缩短；服务端生成速度仍约为 **14.3 token/s**。散点是各组 5 次正式请求，误差线为样本标准差。提示词、命中日志与逐次结果见[流式服务与 KV 前缀复用实验](notes/Jetson_Day03_流式时延与前缀KV复用.md)。

![同一长提示复用前缀 KV 后，平均首段正文延迟从 535.48 降到 85.70 毫秒，服务端生成速度基本不变](results/jetson_day3_20261202/service_comparison.png)

## 🔬 核心贡献

- **低位宽模型与跨架构部署。** 先把 Hugging Face 权重转换为 FP16 GGUF，再从同一份 GGUF 生成 Q8_0、Q4_K_M。用 CMake 在 RTX 3090（x86_64）和 Jetson（ARM64）分别编译启用 CUDA 的 llama.cpp；共同基准的三档模型均有 **29/29 层卸载到 GPU**。Q4_K_M 的 GGUF 文件约 **940 MiB**；板端还分别记录了 KV 缓冲区和整机 RAM。[GGUF 生成与文件大小核对](notes/Day07_GGUF量化与生成检查.md) · [两种架构的部署与 GPU 卸载验证](notes/Jetson_Day01_ARM部署与共同基准.md)
- **性能基准与参数调优。** 图 1 的跨平台对照统一用 `ub=128`。随后在 RTX 3090 上固定 **512-token 输入**，单独改变微批次上限并交换 FP16、Q8_0 的测量顺序：`ub=128` 时 Q8_0 比 FP16 **慢约 14.8%**，`ub=512` 时反而**快约 11.4%**。输入是 512 token，不代表一次就处理 512 token；这两组实验的结论可以同时成立。vLLM 的单请求和 4 请求批量基准则按实际输出 token 数计算吞吐。[固定输入的微批次对照](notes/Day08_Prefill_Decode与微批次基准.md) · [vLLM 单请求与批量吞吐](notes/Day11_vLLM批量生成与性能评估.md)
- **流式服务与跨请求 KV 前缀复用。** 搭建板端 HTTP 服务，为同一长提示设置复用与不复用两组，并用服务端返回的缓存 token 数核对命中。复用已有的前缀 K/V 后，服务端需要重新处理的提示 token 从 **285 减到 1**，首段正文明显提前，后续生成吞吐基本持平。另做约 20 分钟的串行服务测试，统计首段正文延迟和完整响应时间的 P95。[前缀命中与输入重算对照](notes/Jetson_Day03_流式时延与前缀KV复用.md) · [持续服务的请求分布](notes/Jetson_Day04_持续服务与ORT部署.md)
- **端侧资源测量与 KV 容量核对。** 用 `tegrastats` 记录功率、温度和整机内存，并结合进程 RSS、`/proc/vmstat` 观察长输入时的内存压力。单槽预分配 **512 / 2048 / 4096 token** 时，日志中的 FP16 KV 缓冲区分别为 **14 / 56 / 112 MiB**，与按模型结构计算的容量一致。[功耗模式与板端监控](notes/Jetson_Day02_设备对照与功耗模式.md) · [长输入的内存与换页记录](notes/Jetson_Day05_ORT调优与长输入资源.md) · [KV 容量公式与分配日志](notes/Jetson_Day06_KV容量与质量验收.md)
- **AWQ 加载排错与内核验证。** Day 10 用 vLLM 检查 AWQ 生成时，模型能加载，五条提示却都只生成 `!`。切换 Eager、CUDA Graph 和两种 AWQ 内核仍复现，随后用同一提示发现 BF16、FP16 源模型首步能选出正确 token，AWQ 的首步分数却全零。核对检查点和 vLLM 0.5.4 的 Qwen2 加载代码后，找到唯一保存的共享权重键 `lm_head.weight` 被跳过的问题。在副本中改为 `model.embed_tokens.weight`，校验张量数据区哈希一致，三道算术题恢复正确。[Day 10：从异常输出到共享权重修复](notes/Day10_AWQ量化与共享权重加载.md)
  - 改名解决了原始生成故障；Marlin 修复后虽通过了这一组初步功能对照，重复运行仍出现输出变化，因此性能主表采用原始 AWQ 内核。AWQ 权重文件较 **BF16 源权重**小 **62.8%**；同一显存预算下 GPU KV 块从 **14,504 增至 18,874**，同负载的单请求端到端输出吞吐则比 **FP16 Eager** 低（**82.38 → 73.68 token/s**）。[Day 11：显存预算与吞吐对照](notes/Day11_vLLM批量生成与性能评估.md) · [Day 12：Marlin 重复性验证](notes/Day12_vLLM内核与生成稳定性.md)
- **ONNX 导出、执行核验与输出验证。** 将 FP16 模型导出为 ONNX，在 Jetson 配置 ARM64 运行环境，用算子 profile 核对 MatMul 和 Attention 的 CUDA 执行记录。模型复述输入时，按导出配置补齐严格归一化选项，再与 HF 比对输出 token ID。另用同语料 PPL 和固定指令评估量化代价：Q4 的 HTTP 验收中 **10/10 次调用成功，8 项自动要求通过 5 项**。[模型导出与输入输出接口](notes/Day13_ONNX导出与模型接口.md) · [板端算子执行与归一化排查](notes/Jetson_Day04_持续服务与ORT部署.md) · [同源输出与指令验收](notes/Jetson_Day06_KV容量与质量验收.md)

<a name="weight-coding"></a>

## 📦 从数据压缩到权重编码

我在浮点数据压缩中用过「先量化，再对整数做无损编码」。把它用到模型权重上，先要看 **Q8_0 的整数分布究竟还剩多少冗余**。我解析了 GGUF 的 Q8_0 块，保留 FP16 尺度，单独统计量化整数。全量扫描覆盖 **197 个 Q8_0 张量、约 15.44 亿个整数**。

| 编码方案 | 怎么算成本 | 结果 |
| --- | --- | --- |
| **定长索引＋例外流** | 高频值用 $b$ 位索引；低频值仍写一个例外索引，再在例外流里写完整 8 位值。例外比例为 $p$ 时，平均代价为 $b+8p$ bit/整数。 | **没有空间收益。** 对每个张量从 4、5、6、7 位索引里选成本最低的一档，结果仍为 **8.118–8.810 bit/整数**，全部高于原始 8 bit；加查找表后还会更大。 |
| **静态 Huffman＋独立分块** | 每个张量用实际频率构建码表，每 4096 个整数单独写一段，保留尺度并计入码表、记录头、字节填充和每块 16 B 索引。 | 权重整数的加权平均码长为 **7.6818 bit/整数**。计入上述成本后，估算这批 Q8_0 数据可节省 **3.36%**。 |

在先测的 7 个张量上，分块后仍用原码表，块索引和字节填充将估算收益从 **3.63% 降到 3.25%**。在线推理沿用 GGUF；本次做到码长和存储开销估算，GPU 解码速度留待验证。

[Day 15：编码原理、成本口径和结果分析](notes/Day15_Q8权重无损编码分析.md) · [定长索引成本脚本](scripts/q8_codec_probe.py) · [Huffman 码长与熵的计算](scripts/q8_huffman_probe.py) · [197 个张量的逐项数据](results/q8_huffman_all_4096.csv)

<a name="learn"></a>

## 🧪 动手指南

**从手算一次注意力，到部署自己的量化模型。** 只有 CPU 也能做注意力和量化小实验；有 NVIDIA GPU，可以继续对比三档 GGUF；有 Jetson，还能把模型跑成本机 HTTP 服务。每条路线都有运行命令和对应的实验记录。

### 🗺️ 学习路线

| 路线 | 实验笔记 | 实践产出 |
| --- | --- | --- |
| **基础：从模型输入到量化** | [Day 01：模型与张量](notes/Day01_模型与张量基础.md) → [Day 02：手算注意力](notes/Day02_Transformer与因果注意力.md) → [Day 03：KV 与显存](notes/Day03_KV缓存与显存测量.md) → [Day 04：固定输入与生成基线](notes/Day04_固定输入与生成基线.md) → [Day 05：手算量化](notes/Day05_对称与非对称量化.md) | 用 CPU 手算注意力和量化误差；在 RTX 3090 上保存固定提示的模型回答，供后续对照 |
| **RTX 3090：测量化的速度和质量** | [Day 06：编译与转换](notes/Day06_llama_cpp编译与GGUF转换.md) → [Day 07：生成 Q8/Q4](notes/Day07_GGUF量化与生成检查.md) → [Day 08：吞吐与微批次](notes/Day08_Prefill_Decode与微批次基准.md) · [Day 09：PPL 与结构化输出](notes/Day09_PPL与结构化输出评估.md) | 三档 GGUF、分阶段吞吐和量化质量记录 |
| **Jetson：部署与流式服务** | [Jetson Day 01：ARM64 部署](notes/Jetson_Day01_ARM部署与共同基准.md) → [Jetson Day 02：设备与功耗模式](notes/Jetson_Day02_设备对照与功耗模式.md) → [Jetson Day 03：流式服务与前缀 KV](notes/Jetson_Day03_流式时延与前缀KV复用.md) → [Jetson Day 04：持续服务与 ORT 部署](notes/Jetson_Day04_持续服务与ORT部署.md) | 本机流式服务、KV 复用对照和持续监控 |
| **Jetson：ORT 调优与质量验收** | [Jetson Day 05：图优化与长输入](notes/Jetson_Day05_ORT调优与长输入资源.md) → [Jetson Day 06：KV 容量与质量验收](notes/Jetson_Day06_KV容量与质量验收.md) | 运行时吞吐、长输入内存、源模型输出对照 |
| **进阶：推理框架与编码实验** | [Day 10：AWQ 加载](notes/Day10_AWQ量化与共享权重加载.md) · [Day 11：vLLM 吞吐](notes/Day11_vLLM批量生成与性能评估.md) · [Day 12：内核重复性](notes/Day12_vLLM内核与生成稳定性.md) · [Day 13：ONNX 导出](notes/Day13_ONNX导出与模型接口.md) · [Day 14：ORT 生成](notes/Day14_ORT_GenAI生成与计时.md) · [Day 15：Q8 权重编码](notes/Day15_Q8权重无损编码分析.md) | 跟踪一次权重加载故障、运行另一条推理链路，或估算整数编码能节省的空间 |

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
<b>想动手，就 Fork 后只改一个变量：微批次、KV 前缀复用或功耗模式，看看你的设备会给出什么答案。</b><br>
如果这套笔记帮你少踩一个坑，欢迎点个 ⭐ Star，之后回来接着做。
</div>
