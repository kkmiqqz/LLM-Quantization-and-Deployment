# Day 06：llama.cpp编译与FP16 GGUF转换

## 一、实验内容与目的

把 HuggingFace (HF) 模型目录转换为 llama.cpp 能够读取的 GGUF 格式，编译带 CUDA 的 C++ 推理引擎，并用一次真实的中文问答验证链路是否跑通。
**注意**：本篇只是完成“文件格式”和“执行引擎”的迁移，先跑通 FP16 原版。把模型真正“压小”的量化动作在 Day 07 进行。

## 二、预备知识

### 2.1 为什么要离开 PyTorch？什么是 GGUF 格式？
在 Day 1 到 Day 5 我们都在用 HuggingFace 的 transformers 和 PyTorch 运行模型。但如果你要把模型部署到一台没有装 Python、没有装 PyTorch，甚至只是一台树莓派或者手机上，怎么办？

llama.cpp 就是答案。

它是一个纯 C/C++ 编写的推理引擎。它没有庞大的外部依赖，能在任何支持 C++ 的平台上编译运行。它对内存的极致管理（使用了 mmap 内存映射技术）使得大模型能在端侧设备上跑出惊人的速度。

之前下载的HF的Qwen 模型，文件结构是散装的：一个 config.json（配置文件）、一个 model.safetensors（权重文件）、还有一堆 tokenizer.json。
GGUF (GPT-Generated Unified Format) 是 llama.cpp 独创的一种单文件格式。

All-in-One：它把模型的超参数、词表、甚至聊天模板，全部打包进一个 .gguf 文件里。

易于分发：你只需要把这一个文件发给别人，别人就能直接跑。

天生为量化而生：GGUF 格式在设计之初，就预留了极好的数据块结构，支持各种极端的量化算法（如 Q4_K_M）。
### 2.2 转换精度、文件大小与运行内存
源模型的默认配置是 BF16，本篇通过 `--outtype f16` 转换为 FP16。
*   BF16 和 FP16 都占 2 个字节，所以**仅做格式转换，模型大小几乎不会变**（原版约 3.1GB，转换后约 2.9GB，差异主要来自元数据）。千万别期待这一步能把模型缩小 4 倍，那是量化的活儿。
*   模型存在硬盘上，但跑推理时，权重会被读进显存，还会产生 KV Cache（Day03）和临时工作区。所以，文件大小和显存峰值是两码事。

### 2.3 编译、CUDA与后端分别指什么
源码是程序的描述，CPU/GPU不能直接把 C++ 或 CUDA 源码当作可执行机器指令。**编译**负责将源码转换成目标设备能执行的程序和库。

| 名称 | 在本实验中负责什么 |
| --- | --- |
| CMake | 根据配置生成构建任务，选择启用哪些功能 |
| C/C++编译器 | 生成CPU一侧的程序代码 |
| CUDA Toolkit / nvcc | 为NVIDIA GPU相关代码提供编译工具及开发组件 |
| CUDA后端 | 推理引擎中将支持的计算交给GPU执行的部分 |
| NVIDIA驱动 | 支持操作系统和程序访问GPU |

本机 RTX 3090 对应计算能力 8.6，编译参数中写作 `86`。后续 Jetson 属于另一种 CPU/GPU 平台，需要使用对应架构原生构建，不能直接复制 3090 上的可执行文件来运行。

### 2.4 本篇会用到哪些程序

| 程序 | 作用 |
| --- | --- |
| `convert_hf_to_gguf.py` | 把HF目录转换为GGUF |
| `llama-cli` | 在终端中加载模型、输入问题并生成文本 |
| `llama-bench` | 运行固定工作量的性能基准，Day08使用 |
| `llama-quantize` | 生成不同量化表示，Day07使用 |
| `llama-server` | 将模型作为常驻HTTP服务，Jetson章节使用 |
| `llama-perplexity` | 在指定文本上计算PPL，Day09使用 |

先构建这些目标，再转换和问答检查，就能把“文件是否可读”与“执行程序是否准备好”接在同一条操作链路上。

## 三、实验设计

RTX3090，编译目标架构 86；源提交记录为 `f477f795cb071baf5b8af6488378366a72034ac4`。源HF模型默认配置为BF16，转换目标为FP16 GGUF。原始记录包含CUDA Toolkit 11.8.89。

## 四、操作步骤与核心指令

项目与模型目录按[README](../README.md)准备。以下是对应源码版本的构建与转换步骤：

```bash
cd /root/rivermind-fs/llama.cpp
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CUDA_NCCL=OFF
cmake --build build -j4 \
  --target llama-cli llama-bench llama-server llama-quantize llama-perplexity

python3 -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
python3 convert_hf_to_gguf.py \
  /root/rivermind-data/models/qwen-hf \
  --outfile /root/rivermind-data/models/qwen-f16.gguf --outtype f16
```

这两条 CMake 命令分成“配置”和“构建”：`-S` 指定源码目录，`-B` 指定构建目录，`-D名称=值` 设置构建选项；`--build` 执行构建，`-j4` 限制并行任务数，`--target` 选择要生成的程序。

`GGML_CUDA` 启用 CUDA，86 对应 3090。NCCL 是用于 GPU 间通信的库，本例为单卡并关闭该功能；转换依赖应放在独立环境中，保留已兼容的 NumPy 约束。

功能检查：
```bash
cd /root/rivermind-fs
./llama.cpp/build/bin/llama-cli \
  -m /root/rivermind-data/models/qwen-f16.gguf \
  -p "只回答：部署测试成功" -n 20 -ngl 99
```

`-ngl` 指定交给 GPU 执行的层数（常称为 GPU offload），`99` 在这里请求尽量把模型层放到 GPU；实际分配以加载日志为准。交互程序回答后可能继续等待，可输入 `/exit` 退出。

## 五、结果与分析

模型成功加载并回答“部署测试成功。”，CLI 显示 Prompt 475.5 token/s、Generation 123.2 token/s。这是一条短请求的内部计时，不等于端到端延迟，也没有预热重复统计。

文件约 2.9 GiB，转换日志使用十进制显示约 3.1 G。不同显示单位、张量 dtype 和容器内容共同影响大小；不能把这两个显示值当成格式转换带来的压缩收益。

## 六、踩坑记录

| 现象 | 处理与边界 |
| --- | --- |
| NumPy/已有PyTorch接口冲突 | 当时通过约束NumPy到1.x恢复转换；这是特定版本组合，不是NumPy2普遍不可用 |
| NCCL结构成员`maxCTAs`编译错误 | 单卡构建关闭NCCL（`-DGGML_CUDA_NCCL=OFF`）；不靠修改宿主机驱动解决源码接口不兼容 |
| 源码下载中断 | 重试或使用可靠网络；浅克隆需确保仍能取得指定提交 |

## 七、实验结论与适用边界

FP16 GGUF 转换和 CUDA 生成链路已跑通。模型文件可以跨平台迁移，但 x86_64 二进制不能直接在 ARM64（如 Jetson）上运行，后续需要原生编译。推理引擎的优劣需要同条件基准与质量验证，不能由一次 CLI 观察得出。

## 八、数据与代码

- 实验记录：[day06_gguf_test.txt](../results/day06_gguf_test.txt)。
- 源码版本：[llama_cpp_commit.txt](../results/llama_cpp_commit.txt)。
- 转换入口：项目源码树 `llama.cpp/convert_hf_to_gguf.py`；运行前应取得对应版本源码。
- 官方项目：[llama.cpp](https://github.com/ggml-org/llama.cpp)。
---
[前篇](Day05_对称与非对称量化.md) · [总目录](README.md) · [后篇](Day07_GGUF量化与生成检查.md)