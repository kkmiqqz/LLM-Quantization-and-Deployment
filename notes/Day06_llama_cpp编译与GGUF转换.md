# Day 06：llama.cpp编译与FP16 GGUF转换

[前篇](Day05_对称与非对称量化.md) · [总目录](README.md) · [后篇](Day07_GGUF量化与生成检查.md)

## 一、实验内容与目的

把HF模型目录转换为llama.cpp可读取的GGUF，编译CUDA后端，并用一次中文问答确认加载与生成。本篇完成格式与执行链路迁移，不把格式转换当作低位宽量化。

## 二、预备知识

### 2.1 为什么要从HF目录换到GGUF

前面的实验使用Python、Transformers和HF模型目录。HF在这里指Hugging Face生态中的模型保存方式：目录里通常分别放权重、结构配置和分词器文件。

接下来使用另一套执行程序llama.cpp。它不是把已经生成好的回答读出来，而是加载模型参数，执行同样的逐token预测流程。这样的执行软件通常称为**推理引擎或运行时**。

llama.cpp主要使用**GGUF模型容器**：把张量、类型信息，以及模型和分词器等元数据按约定组织起来。一个常见GGUF模型可以是单文件，也可以分片。可以先把转换理解为“把同一模型整理成另一套程序认识的文件布局”。

文件布局与低位宽表示是两个维度：**GGUF也可以保存FP16模型。** 本篇先做FP16转换；Day07才把它量化成Q8/Q4。

### 2.2 转换精度、文件大小与运行内存

源模型文件的默认配置为BF16，本篇指定`--outtype f16`生成FP16 GGUF。BF16与FP16都占2字节，只是位的分配方式不同；转换可能改变数值，不能期待仅凭这一步把主体缩小4倍。

模型文件存放在磁盘上，推理时需要由运行时读取并准备计算。除了参数，仍会产生Day03中的KV、logits及工作区。因此，格式转换后的文件大小与GPU峰值显存需要分别测量。

### 2.3 编译、CUDA与后端分别指什么

源码是程序的描述，CPU/GPU不能直接把C++或CUDA源码当作可执行机器指令。**编译**负责将源码转换成目标设备能执行的程序和库。

| 名称 | 在本实验中负责什么 |
| --- | --- |
| CMake | 根据配置生成构建任务，选择启用哪些功能 |
| C/C++编译器 | 生成CPU一侧的程序代码 |
| CUDA Toolkit / nvcc | 为NVIDIA GPU相关代码提供编译工具及开发组件 |
| CUDA后端 | 推理引擎中将支持的计算交给GPU执行的部分 |
| NVIDIA驱动 | 支持操作系统和程序访问GPU |

因此，既要有可用GPU与驱动，也要让编译出的llama.cpp启用CUDA后端。某个PyTorch安装包能使用CUDA，不代表源码编译所需的`nvcc`也已准备好。

本机RTX3090对应计算能力8.6，编译参数中写作`86`。后续Jetson属于另一种CPU/GPU平台，需要使用对应架构原生构建，不能直接复制3090上的可执行文件来运行。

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

RTX3090，编译目标架构86；源提交记录为 `f477f795cb071baf5b8af6488378366a72034ac4`。源HF模型默认配置为BF16，转换目标为FP16 GGUF。原始记录包含CUDA Toolkit 11.8.89；不同日期的PyTorch自带CUDA版本另记，不能混成一个全程环境。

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

这两条CMake命令分成“配置”和“构建”：`-S`指定源码目录，`-B`指定构建目录，`-D名称=值`设置构建选项；`--build`执行构建，`-j4`限制并行任务数，`--target`选择要生成的程序。源码与构建产物分开，便于为CPU、CUDA或其他设备保留不同配置。

`GGML_CUDA`启用CUDA，86对应3090。NCCL是用于GPU间通信的库，本例为单卡并关闭该功能；相应接口错误与处理见踩坑记录。转换依赖应放在独立环境中，保留已兼容的NumPy约束，不在已有混合环境里随意升级。

功能检查：

```bash
cd /root/rivermind-fs
./llama.cpp/build/bin/llama-cli \
  -m /root/rivermind-data/models/qwen-f16.gguf \
  -p "只回答：部署测试成功" -n 20 -ngl 99
```

`-ngl`指定交给GPU执行的层数，这常称为GPU offload，不是删除模型或卸载软件。`99`在这里请求尽量把模型层放到GPU；实际分配以加载日志为准。交互程序回答后可能继续等待，可输入`/exit`退出。

## 五、结果与分析

模型成功加载并回答“部署测试成功。”，CLI显示Prompt475.5token/s、Generation123.2token/s。这是一条短请求的内部计时，不等于端到端延迟，也没有预热重复统计。

文件约2.9GiB，转换日志使用十进制显示约3.1G。不同显示单位、张量dtype和容器内容共同影响大小；不能把这两个显示值当成格式转换压缩收益，也不能说少数张量变为FP32会让文件变小。

Day01的1.38秒与本轮CLI的123.2token/s采用不同提示、长度和计时口径，因此不据此宣称“C++比PyTorch快5倍”，更不能把差距全部归因于Python解释器或GIL。

## 六、踩坑记录

| 现象 | 处理与边界 |
| --- | --- |
| NumPy/已有PyTorch接口冲突 | 当时通过约束NumPy到1.x恢复转换；这是特定版本组合，不是NumPy2普遍不可用 |
| NCCL结构成员`maxCTAs`编译错误 | 单卡构建关闭NCCL；不靠修改宿主机驱动解决源码接口不兼容 |
| 源码下载中断 | 重试或使用可靠网络；浅克隆需确保仍能取得指定提交 |

## 七、实验结论与适用边界

FP16 GGUF转换和CUDA生成链路已跑通。模型文件可以迁移，但x86_64二进制不能直接在ARM64运行；后续Jetson会原生编译。推理引擎优劣需要同条件基准与质量验证，不能由一次CLI观察得出。

## 八、数据与代码

- 实验记录：[day06_gguf_test.txt](../results/day06_gguf_test.txt)。
- 源码版本：[llama_cpp_commit.txt](../results/llama_cpp_commit.txt)。
- 转换入口：项目源码树 `llama.cpp/convert_hf_to_gguf.py`；运行前应取得对应版本源码。
- 官方项目：[llama.cpp](https://github.com/ggml-org/llama.cpp)。
