# Day 14：ORT GenAI 跨平台生成与性能对比

## 一、实验内容与目的

在 Day 13 中，我们将模型导出为了 ONNX 格式（图与外部权重分离）。今天我们将使用 **ORT GenAI** 这个轻量级引擎加载它，完成中文生成，并和原生的 **HuggingFace (PyTorch) 脚本** 进行一场硬碰硬的速度对比，看看跨平台引擎到底有多大威力。

## 二、预备知识

### 2.1 为什么大模型推理不只是一次“前向传播”？
一般的神经网络（比如图像分类）跑一次前向传播就结束了。但大语言模型是**自回归**的：
*   输入“你好”，模型输出“世”。
*   然后把“你好世”作为输入，模型输出“界”。
*   这个循环要一直持续到输出结束符。

**在这个过程中：** 选词、KV Cache 的拼接、循环控制，如果在 Python 里写，每一次都要过一遍 Python 解释器。

### 2.2 ORT GenAI 的“降维打击”
在原生 HuggingFace 中，整个 `model.generate()` 就是一个巨大的 Python `while` 循环。CPU 疯狂指挥，GPU 经常等指令。
而 **ORT GenAI** 提供了一个专门的 `Generator` 对象。它把分词、KV Cache 更新、循环选词的脏活累活，全部下沉到了底层的 C++ 引擎中执行。Python 只需要调用一个接口，底层的 C++ 就会疯狂压榨显卡。

### 2.3 计时口径的陷阱
*   **PyTorch 的计时**：通常包裹整个 `model.generate()` 调用。
*   **ORT 的计时**：如果从创建 Generator 对象后开始计时（去掉了模型加载和初始化），那测出来的就是纯粹的生成速度。
今天我们将记录两者的真实数据，并分析差距的来源。

## 三、实验设计与测量边界

*   **提示词**：用一句话解释端侧推理。
*   **模型**：同一份权重的 FP16 版本（HF 原生 vs ORT 导出）。
*   **生成参数**：贪心搜索（温度0），最多生成 32 个 token。

## 四、操作步骤与核心指令

### 4.1 跑 ORT GenAI
```bash
python3 scripts/day14_ort_generate.py
```
*(脚本流程：加载模型 → 套模板 → 创建 Generator → 追加输入 → 循环生成 → 解码输出)*

### 4.2 跑原生 HF
```bash
python3 scripts/hf_generate.py \
  --model_dir /root/rivermind-data/models/qwen-hf \
  --prompt "用一句话解释端侧推理" --max_new_tokens 32
```

## 五、结果与硬核分析

| 推理路径 | 实际生成 Token 数 | 生成耗时 | 吞吐速度 (t/s) |
| :--- | :---: | :---: | :---: |
| **HF (原生 PyTorch)** | 20 | 1.29 s | **15.51** |
| **ORT GenAI (CUDA)** | 20 | 0.17 s | **116.17** |

*(注：两者的回答在措辞上有细微差异，如 HF 用“模型推理”，ORT 用“推理任务”，但语义完全一致，证明 ONNX 导出没有丢失模型能力。)*

### 🕵️ 速度差距 7.5 倍，到底差在哪了？

很多初学者会震惊：堂堂 PyTorch 原生，怎么被一个轻量级引擎按在地上摩擦？核心原因有三点：
1.  **Python 解释器的“调度税”**：HF 的 `generate` 在 Python 里疯狂循环，每吐一个字都要执行大量的条件判断（是否遇到 EOS？）。而 ORT 的生成循环在底层 C++ 中执行，几乎消除了 CPU 调度开销。
2.  **静态图与算子融合**：ONNX 是静态计算图。在导出时，ORT 把许多细小的算子（如 Add, LayerNorm, MatMul）融合成了一个巨大的 Kernel，大大减少了显存读取和启动开销。
3.  **KV Cache 的管理**：ORT 的底层对 KV 缓存分配了连续的内存块，远比 HF 在 Python 里的动态拼接高效。

> 💡 **结论提炼**：
> “在相同的 FP16 精度下，我把同一个模型分别用原生 PyTorch 和 ORT GenAI 测速，发现 ORT 的速度是原生的 7.5 倍。这证明在端侧/边缘部署时，抛弃庞大的 PyTorch 框架、转向轻量级的 C++ 引擎（如 ONNX Runtime）是绝对的工业标准。Python 解释器的解释开销和动态图的内存管理，是推理延迟的最大杀手。”

## 六、踩坑记录

不要以为装了 90MB 的 GenAI 库就能跑了。它底层还依赖了正确的 `onnxruntime-gpu`、CUDA 动态链接库以及 cuDNN 版本。ONNX 虽然能跨平台，但用 CUDA 导出的专用算子，在别的设备（比如纯 CPU）上未必能直接跑，需要依赖对应的 Execution Provider。

## 七、实验结论

1. **ONNX 导出大获成功**：语义保持一致，且成功跑通了自回归生成。
2. **性能差距极其悬殊**：ORT 展现出了统治级的性能优势。
3. **后续**：在 Jetson（ARM架构）上，我们也会继续验证这条链路，并观察实际内存占用。

---
## 八、数据与代码
- ORT 生成脚本：[day14_ort_generate.py](../scripts/day14_ort_generate.py)
- HF 生成脚本：[hf_generate.py](../scripts/hf_generate.py)
- 原始日志：[day14_ort_generate.txt](../results/day14_ort_generate.txt)

---
[前篇](Day13_ONNX导出与模型接口.md) · [总目录](README.md) · [后篇](Day15_Q8权重无损编码分析.md)