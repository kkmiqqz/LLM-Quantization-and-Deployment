# Day 10：AWQ量化、vLLM部署与共享权重加载排错实录

## 一、实验内容与目的

在 Day 07 我们完成了端侧的 GGUF 量化。但在云端服务器上，我们需要面对高并发场景，因此今天我们将：
1. 使用 **AWQ 算法** 生成 W4A16 模型。
2. 在 **vLLM 推理引擎** 中执行中文问答。
3. 探查量化后的文件结构与张量变化。
4. **排雷**：解决实验中出现的“模型加载成功，但输出满屏感叹号”的底层 Bug。

## 二、预备知识

### 2.1 为什么选 AWQ？为什么选 vLLM？
*   **为什么不用 GGUF？** GGUF 更适合 C++ 端侧单机运行。在云端（高并发服务），我们需要更成熟的 Python GPU 推理生态。
*   **AWQ (Activation-aware Weight Quantization)**：这是一种云原生主流的量化方法。它通过观察“激活值”的分布，找出权重中那 1% 极其重要的通道，并在量化前对其进行数学等价的缩放保护。本次使用 W4A16（权重4-bit，激活16-bit），既极大压缩了体积，又保住了精度。
*   **vLLM**：云端推理的霸主。它引入了 PagedAttention（显存分页管理）和 Continuous Batching（连续批处理），能把 GPU 的并发吞吐量榨干。
  
在云端做服务，如果直接用 HuggingFace 的 Python 脚本跑模型，会遇到两大“绝症”。vLLM 正是对症下药：

**绝症一：KV Cache 的“圈地运动”（显存碎片化）**
*   **传统做法有多蠢？** 当 10 个用户同时发请求，系统不知道他们每个人要生成多长的文本（有人只问一句话，有人要写 1000 字）。为了安全，传统框架会按照“最大长度”给每个用户强制预分配一大块**连续显存**。
*   **结果**：显存里全是一个个占着茅坑不拉屎的“大坑”，很快就会报 OOM（内存溢出），导致系统拒绝新请求。
*   **vLLM 的解法：PagedAttention（显存分页管理）**。它借鉴了操作系统的虚拟内存机制。它把 KV Cache 切成固定大小的小块（Block），**不需要物理上连在一起**。模型内部维护一个“页表”，记录哪块内存在哪。用多少给多少，彻底消灭显存浪费，同样的 24GB 显存，能塞下多好几倍的并发用户。

**绝症二：GPU 经常在“摸鱼”（静态批处理）**
*   **传统做法有多蠢？** 假设你把 10 个用户的请求打包（Batch）扔给 GPU 算。用户 A 只要生成 5 个字，用户 B 要生成 100 个字。传统框架必须等 B 生成完 100 个字，整批任务才结束，才能接下一批。在这期间，A 的算力槽位一直闲置着，GPU 处于半饥饿状态。
*   **vLLM 的解法：Continuous Batching（连续批处理）**。只要 GPU 算完了 A 的第 5 个字（A 结束了），系统**立刻把排队中的用户 K 塞进这个空出来的槽位**。GPU 里的“生产线”永远满载，谁完事了立刻换下一个，吞吐量直接原地翻倍。

### 2.2 什么是“共享权重”（tied_word_embeddings）？
大模型的最前和最后，各有一个巨大的矩阵：
*   **输入层**：把词映射成向量（Embedding）。
*   **输出层**：把向量映射回词（lm_head）。
在 Qwen 等许多模型设计中，为了省参数，**这两层是共享同一个物理矩阵的**（`tie_word_embeddings=True`）。这为后续的踩坑埋下了伏笔。

## 三、实验设计与核心指令

### 3.1 环境与量化
```bash
cd /root/rivermind-fs
# 执行 AWQ 量化（基于 AutoAWQ）
python3 scripts/day10_awq_quant.py
```
*量化参数：4-bit，group_size=128，zero_point=True，GEMM 布局。*

### 3.2 权重结构检查
```bash
python3 scripts/day10_awq_weights.py \
  --hf-dir /root/rivermind-data/models/qwen-hf \
  --awq-dir /root/rivermind-data/models/qwen-awq \
  --output "$PWD/results/day10_awq/weights"
```

### 3.3 vLLM 功能测试
```bash
python3 scripts/day10_awq_function.py \
  --model-dir /root/rivermind-data/models/qwen-awq \
  --output "$PWD/results/day10_awq/generation" \
  --mode eager
```

## 四、踩坑实录：从 64 个感叹号到共享权重暗坑

### 4.1 从现象往回找：先排执行路径，再查权重加载

**起点是 AWQ 权重的功能检查**。五条不同的提示（包括“1+1等于几”）都得到了 64 个 `!`，直到达到上限。

| 排查步骤 | 想区分什么 | 发生了什么 |
| :--- | :--- | :--- |
| **1. 换内核**<br>用 Eager 绕开 CUDA Graph，再换原始 AWQ 内核 | 错误是否来自图捕获或 Marlin 内核？ | 原样复现。两条计算路径依然加载同一个检查点，切换内核没改变结果。 |
| **2. 查分数**<br>同一条数学题，对比源模型和 AWQ 的 Logits | 输入后的第一步，词表分数有区别吗？ | 源模型输出有限分数，选中 `2`；**AWQ 的 15 万个词表分数全为 0**。贪心算法无奈选到 ID 0，而 ID 0 对应的正好是 `!`。 |
| **3. 对照源码**<br>检查权重名称和 vLLM 加载逻辑 | 文件里的张量是否真正送到了模型参数？ | 发现 HF 用 `model.embed_tokens.weight` 存矩阵，而 AWQ 只存了 `lm_head.weight`。而 vLLM 的 Qwen2 实现里写着：<br>`if config.tie_word_embeddings and "lm_head.weight" in name: continue`<br>**直接跳过了！导致这个最重要的矩阵根本没加载。** |

### 4.2 解决：适配名称，保持张量数据不变

对独立副本将 `lm_head.weight` 改为 `model.embed_tokens.weight`，原模型保留：
```bash
python3 scripts/day10_awq_shared_weights.py \
  --source /root/rivermind-data/models/qwen-awq \
  --destination /root/rivermind-data/models/qwen-awq-tiedfix
```
*(该脚本仅修改 Safetensors 头信息中的名称，按块复制数据并校验 SHA256。数据字节完全没变，没有重新量化。)*

修复后，三道算术题恢复正确，中文回答也顺利输出。

## 五、实验结果与硬核分析

### 5.1 权重压缩与结构对比
| 检查项 | HF 源权重文件 | AWQ 量化权重文件 |
| :--- | ---: | ---: |
| 权重文件大小 | 2944.44 MiB | **1094.63 MiB** |
| 压缩率 | - | **缩小约 62.82%（接近 1/2.69）** |
| 浮点张量 | 338 个 BF16 | 338 个 FP16 |
| 打包整数张量 | 0 | 392 个 INT32（4-bit 打包） |

**分析**：W4A16 的压缩效果极其显著。文件中出现的 392 个 INT32 张量，是因为 GPU 硬件处理 4-bit 数据时，通常将 8 个 4-bit 权重打包进一个 32-bit 整数中进行算子加速。

### 5.2 生成质量与指令遵循
| 用例 | 修复后的输出 | 结果评价 |
| :--- | :--- | :--- |
| 算术题 (1+1, 7x8等) | `2`, `56`, `7` | ✅ 全部严格匹配 |
| 设备编号提取 | `设备编号：JETSON-07，功耗模式...` | ⚠️ 信息正确，但没有“只输出编号” |
| 两句话解释量化 | 解释了浮点到定点，但只有一句话 | ⚠️ 内容相关，未满足格式要求 |

## 六、实验结论

1. **加载成功 ≠ 权重正确**：这是部署大模型最容易踩的坑。如果模型不报错但输出乱码/符号，大概率是权重的 Key 映射对不上。必须学会看源码和排查 Logits。
2. **AWQ 的性价比**：用极小的 PPL 损失换取了 62.8% 的体积缩小，且算术逻辑完全保留。
3. **指令遵循的边界**：量化后的模型在“格式约束”上（如只输出编号、限制两句话）会出现一定程度的退化。在实际业务中，需要对输出做正则后处理，或者使用 vLLM 的 `guided_decoding`（语法约束解码）。

---
## 七、数据与代码
- 量化与修复：[day10_awq_quant.py](../scripts/day10_awq_quant.py) | [day10_awq_shared_weights.py](../scripts/day10_awq_shared_weights.py)
- 权重检查：[day10_awq_weights.py](../scripts/day10_awq_weights.py)
- 生成记录：[day10_awq_function.py](../scripts/day10_awq_function.py) | [summary.json](../results/day10_awq/summary.json)

---
[前篇](Day09_PPL与结构化输出评估.md) · [总目录](README.md) · [后篇](Day11_vLLM批量生成与性能评估.md)
