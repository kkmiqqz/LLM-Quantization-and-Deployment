# Day 13：ONNX 导出、外部权重与模型接口

[前篇](Day12_vLLM内核与生成稳定性.md) · [总目录](README.md) · [后篇](Day14_ORT_GenAI生成与计时.md)

## 一、实验内容与目的

端侧部署除了用纯 C++ 的 llama.cpp，工业界另一大主流流派是 **ONNX Runtime**。
今天我们要把 HuggingFace 的 PyTorch 模型，导出成 ONNX 格式（FP16，CUDA 目标）。这不仅是为了换一个引擎跑，更是为了理解**“静态计算图”**与**“外部权重”**的机制，为跨平台轻量级交付打下基础。

## 二、预备知识

### 2.1 什么是 ONNX 静态图？
PyTorch 是基于 Python 的动态图框架，体积庞大，很难直接塞进手机或车机里。**ONNX（Open Neural Network Exchange）** 就像一个“跨平台翻译官”，它把 PyTorch 的计算步骤，翻译成了一种任何硬件都能看懂的标准化格式（计算图）。

*   **什么是计算图？** 在 PyTorch 里，数据是边算边生成图的（动态图）；而在 ONNX 里，整个流程被固化成了一张“流程图”（静态图），从输入到输出，每一步（算子）都被记录得清清楚楚。

### 2.2 灵魂拷问：ONNX 静态图 和 CUDA Graph 是一回事吗？
**完全不是！** 这是很多新手甚至老手都容易混淆的两个概念。它们处在完全不同的层级，解决不同的问题：

| 维度 | ONNX 静态图 | CUDA Graph（图捕获） |
| :--- | :--- | :--- |
| **层级位置** | **模型表示层（顶层）** | **硬件执行层（底层）** |
| **主要目的** | 脱离 Python，实现**跨平台/跨硬件**部署 | 消除 CPU 调度开销，**榨干 GPU 算力** |
| **硬件限制** | 任何硬件（CPU、GPU、NPU、手机） | 专门针对 NVIDIA GPU |
| **形象比喻** | **建筑蓝图**（不管谁照着图纸都能盖楼） | **游戏宏命令**（一键自动连招，省去按键盘的时间） |

**它们如何配合？** 你完全可以用 ONNX Runtime 加载 ONNX 静态图，然后在底层开启 CUDA Graph 来加速它。一个负责“跨平台”，一个负责“提速度”。

### 2.3 为什么需要“外部权重”？
导出后的 ONNX 模型目录里，有两个核心文件：
*   `model.onnx`（只有 167 KB）：这是**“建筑蓝图”**，记录了计算图结构。
*   `model.onnx.data`（高达 2.9 GB）：这是**“建材”**，即真正的权重参数。

把“蓝图”和“建材”分开存（External Data 机制），是因为标准的 ONNX 文件格式很难一次性读写 2GB 以上的大文件。分离后，各种推理引擎（ORT）就能更高效地通过内存映射（mmap）加载大文件。

### 2.4 自回归生成的秘密：KV Cache 的输入与输出
传统神经网络是一次输入、一次输出，但大语言模型是自回归的。
所以，导出 ONNX 时，它的接口极其特殊：
*   **输入**：不仅是当前的 Token ID，还有历史积累的 KV Cache（命名为 `past`）。
*   **输出**：不仅是预测的下一个词的分数（Logits），还有更新后的 KV Cache（命名为 `present`）。
*   **生成循环**：输入ID + past → 模型 → Logits + present → 选出新Token → 把 present 作为下一步的 past → 循环往复。

### 2.5 ORT 与 Execution Provider (EP)
*   **ONNX Runtime (ORT)**：加载 `.onnx` 文件的执行引擎。
*   **Execution Provider (EP)**：翻译成大白话就是“显卡/CPU 驱动”。比如 `CUDAExecutionProvider` 负责把计算调度给 N 卡，`CPUExecutionProvider` 负责用 CPU 算。

## 三、实验设计与环境记录

*   **环境**：RTX 3090 服务器。
*   **导出工具**：`onnxruntime-genai-cuda==0.11.4`，配套 `onnxruntime-gpu==1.23.2`，以及 `transformers==4.51.3`。
*   **输入**：`/root/rivermind-data/models/qwen-hf`。
*   **输出**：`/root/rivermind-data/models/qwen-ort-cuda`。

## 四、操作步骤与核心指令

### 4.1 执行导出
使用微软官方的 Model Builder 工具，指定输入、输出，以及目标是 FP16 还是 CUDA：

```bash
python3 -m onnxruntime_genai.models.builder \
  -i /root/rivermind-data/models/qwen-hf \
  -o /root/rivermind-data/models/qwen-ort-cuda \
  -p fp16 -e cuda
```

### 4.2 检查产物结构
```bash
ls -lh /root/rivermind-data/models/qwen-ort-cuda/
python3 -m json.tool /root/rivermind-data/models/qwen-ort-cuda/genai_config.json
```

### 4.3 只读取图结构（不加载权重）
为了防止 Python 内存撑爆，我们只读取图结构：
```python
import onnx

model = onnx.load(
    "/root/rivermind-data/models/qwen-ort-cuda/model.onnx",
    load_external_data=False,
)
print(f"输入节点数: {len(model.graph.input)}, 输出节点数: {len(model.graph.output)}")
```

## 五、结果与硬核分析

### 5.1 产物文件清单
| 文件 | 大小 | 作用 |
| :--- | :--- | :--- |
| `model.onnx` | 约 167 KiB | 计算图结构（蓝图） |
| `model.onnx.data` | **2952.40 MiB** | FP16 外部权重（建材） |
| `genai_config.json` | 约 1.8 KiB | 模型配置：定义了分词器、生成策略等 |
| tokenizer 相关 | 约 11 MiB | 词表映射 |

### 5.2 接口数量揭示了什么？
运行 4.3 的代码，你会看到：**输入节点 58 个，输出节点 57 个**。为什么这么多？
*   因为 Qwen 有 28 层 Transformer。每一层都有自己的 KV Cache。
*   28 层 × 2（K 和 V）= 56 个历史缓存输入。再加上 `input_ids` 和 `attention_mask`，正好 58 个输入。
*   输出端，28 层对应的 56 个更新后的 KV，加上最后的 `logits` 输出，正好 57 个。
*(这说明 ONNX 的接口完美映射了自回归生成所需的 KV 机制。)*

## 六、踩坑记录（环境依赖地狱）

| 问题现象 | 处理与经验 |
| :--- | :--- |
| 导入主包成功，但 builder 找不到 `onnx_ir` | 生成工具的依赖比运行库多，需要单独安装 `onnx-ir`。 |
| 安装新依赖导致 NumPy 自动升级，影响已有环境 | 必须严格锁死版本（如强制 numpy==1.26.4），独立虚拟环境最佳。 |
| builder 需要的 Transformers 接口缺失 | 指定 `transformers==4.51.3` 以匹配 Model Builder 的需求。 |

## 七、实验结论

1. **跨平台交付的起点**：我们已经成功生成了 `model.onnx`（图）和 `.data`（权重），并验证了 58 进、57 出的 KV Cache 级联接口。
2. **下一步**：光有图还不能跑，明天（Day 14）我们将使用 ORT GenAI 加载这个目录，并实际跑通流式对话，测试跨平台引擎的速度。

---
## 八、数据与代码
- 导出指令：`python3 -m onnxruntime_genai.models.builder -i ... -p fp16 -e cuda`
- 模型配置：[genai_config.json](../results/jetson_day4_20261203/raw/results/day4_ort/model_info.txt)
- 官方资料：[ONNX Runtime GenAI](https://onnxruntime.ai/docs/genai/)

---
[前篇](Day12_vLLM内核与生成稳定性.md) · [总目录](README.md) · [后篇](Day14_ORT_GenAI生成与计时.md)