# Day 12：vLLM内核与生成稳定性实测

## 一、 实验内容与目的

在上一节，我们通过开启 `Marlin` 内核和 `CUDA Graph` 把并发吞吐量拉到了极高。但作为工程师，我们不能只看跑分，还得看“跑得快了，模型有没有变傻”。本实验对同一份 AWQ 权重进行不同执行路径的对照，并重点检查在固定输入下的重复生成行为。

| 实验 | 操作 | 目的 |
| --- | --- | --- |
| **执行路径对照** | 原始 AWQ Eager、Marlin Eager、Marlin CUDA Graph | 检查底层内核更换与图捕获，对速度与输出的影响 |
| **重复生成** | 相同输入 ID、温度 0，连续请求 5 次 | 检查回答的重复性，排查浮点误差导致的分叉 |

## 二、 预备知识

### 2.1 计算内核（Kernel）与 Marlin
同一个数学运算（比如矩阵乘法），在 GPU 上可以由不同的底层程序来执行，这就叫不同的**计算内核（Kernel）**。
这就像同一道菜，可以由不同风格的厨师来炒。**Marlin** 就是专门为低精度矩阵乘法定制的一位“特级厨师”。它利用汇编级的优化，把速度拉到了极限，但它改变了数据的计算布局和累加顺序。

### 2.2 CUDA Graph
在传统的 Eager 模式下，GPU 每算一步，CPU 都要喊一嗓子“该算这个了”。如果 CPU 喊话太慢，GPU 就会闲得发呆。
**CUDA Graph** 就是把一整套连贯动作“录制”成一张静态图。下次执行时，直接一键播放，极大减少了 CPU 的调度开销。

### 2.3 显存预算与 KV Cache
`gpu_memory_utilization` 是你在启动 vLLM 时划给引擎的“施工面积”。引擎拿到这块地后，会把模型权重放进去，**剩下的地全用来盖 KV Cache 仓库**。KV Cache 块多，代表能缓存的并发上限更高，但不代表单个请求的延迟就一定低。

### 2.4 选词游戏：为什么温度=0，回答依然会变？
**温度（Temperature）= 0** 意味着模型永远选概率最高的那个词（贪心解码）。理论上，只要分数完全一样，输出就绝对不变。
但现实是，**GPU 的浮点运算是有微小误差的**。
假设模型在预测下一个词时，有 3 个备选：`A: 90%`，`B: 9%`，`C: 1%`。温度=0 时，模型绝对死板，永远只选 A。
但如果 A 和 B 的分数极其接近（比如 `99.99999` 和 `100.00000`），一旦更换了底层内核（计算顺序变了），那个微小的误差就可能让 B 反超 A。
**一旦第一步选错了，后面的历史全变了，整个回答就会像蝴蝶效应一样分叉。**

## 三、 实验设计

| 项目 | 条件 |
| --- | --- |
| 设备与引擎 | RTX3090，vLLM 0.5.4 |
| 权重 | 同一份共享名称适配后的 AWQ 检查点 |
| 共同设置 | FP16 激活、上下文 512、max_num_seqs 4、预算 0.4、seed 42、关闭前缀缓存 |
| 固定提示 | 3道算术、设备编号提取、模型量化解释；输出上限 64，温度 0 |
| 路径 | 原始 AWQ Eager、Marlin Eager、Marlin Graph |

## 四、 操作步骤与核心指令

启动不同执行路径的测试脚本：
```bash
cd /root/rivermind-fs
for mode in eager graph; do
  python3 scripts/day12_awq_kernel_check.py \
    --model-dir /root/rivermind-data/models/qwen-awq-tiedfix \
    --output "$PWD/results/day12_kernels/${mode}_$(date +%Y%m%d_%H%M%S)" \
    --mode "$mode"
done
```

## 五、 结果与分析：Marlin 真的稳吗？

### 5.1 短提示测试：完全一致
在最初的 3 道算术和 1 道解释任务中，三条路径（AWQ、Marlin、Graph）的输出 **Token ID 完全一致**，算术全对，图捕获也成功了。
**结论**：对于简单的短文本，换内核不会出问题。

### 5.2 长文本重复生成：分叉出现了！
当我们把输出上限拉长到 64 token，并连续请求 5 次，诡异的事情发生了：

| 项目 | 原始 AWQ Eager | Marlin Eager |
| :--- | :--- | :--- |
| 5次生成的输出长度 | 33, 33, 33, 33, 33 | **64, 33, 64, 33, 33** |
| 不同完整 Token 序列数 | 1 | **3** |
| 正常 EOS 停止 | 5/5 | **3/5** |
| 达到 64-token 上限(截断) | 0/5 | **2/5** |

**现象**：原始 AWQ 极其稳定；而 **Marlin 内核出现了“精神分裂”**，5 次里有两次生成到了上限被截断，且输出了 3 种不同的序列。

## 六、 踩坑记录与底层原理解析（高能核心）

### 6.1 破案：抓取分数对比！
为了查明 Marlin 为什么会分叉，我们在代码里加了一个 `logits 回调`。由于输入一样，我们直接观察第一步和第 17 步（分叉发生的地方）的分数差异。

| 观察位置 | 原始 AWQ | Marlin |
| :--- | :--- | :--- |
| 首步分数，5次重复 | 相对首次最大差异：**0** | 相对首次差异：**5.855** |
| 第17步分数，同前缀 | 相对首次差异：**0** | 相对首次差异：**3.214** |

**核心破案点**：
在第 17 步，模型要在“点”和“精度”之间选词。
*   在原始 AWQ 中，5 次测试完全一样：“点” 21.8125，“精度” 21.78125，差距极小（**0.03125**）。
*   在 Marlin 中，因为底层汇编改变了浮点累加顺序，导致了微小的**舍入误差**。这个误差虽然只有零点几，但足以抹平那 0.03125 的优势，导致“精度”反超“点”。

一旦模型在第 17 步选了“精度”而不是“点”，历史记录改变，后面的输出就彻底走向了不同的岔路。

### 6.2 多变量控制踩坑
在做性能测试时，如果同时改变“图捕获”、“内核”和“显存预算”，就无法区分到底是谁带来了加速。因此，做性能消融实验，一定要保证只有一个变量在变。

## 七、 实验结论与适用边界

基于本次实测，我们可以得出极其硬核的结论：
1. **原始 AWQ 内核**虽然速度慢，但数值极其稳定，适合对输出一致性要求高的场景。
2. **Marlin 内核**虽然极大地提升了吞吐量，但由于汇编级重排导致的浮点误差，在某些极端情况下会造成模型“分叉”甚至无法正常输出停止符（达到 64 token 截断）。
3. **工程权衡**：在生产环境中，如果必须使用 Marlin 提速，则必须对输出做更严格的后处理（比如强制截断或纠错），或者通过 `vLLM` 调整核函数以换取稳定性。

---
## 八、数据与代码

- 内核生成：[day12_awq_kernel_check.py](../scripts/day12_awq_kernel_check.py)；[Eager结果](../results/day12_kernels/20261204_111454_generation/eager/summary.json)、[Graph结果](../results/day12_kernels/20261204_111454_generation/graph/summary.json)。
- 重复性脚本：[day12_awq_repeatability.py](../scripts/day12_awq_repeatability.py)。
- 无分数观察的自然生成：[AWQ](../results/day12_kernels/20261204_114908_repeatability/awq/natural_outputs.json)、[Marlin](../results/day12_kernels/20261204_114908_repeatability/awq_marlin/natural_outputs.json)。
- 逐步分数与摘要：[AWQ](../results/day12_kernels/20261204_114908_repeatability/awq/summary.json)、[Marlin](../results/day12_kernels/20261204_114908_repeatability/awq_marlin/summary.json)。完整分数数组以NPZ保存在各自目录。
- 长度与原文记录：[raw_generation_006.json](../results/day12_kernels/20261204_113858_stopping/raw_generation_006.json)；对照表：[repeatability_summary.csv](../results/day12_kernels/repeatability_summary.csv)。
- 多变量执行记录：[day12_vllm_compare.txt](../results/day12_vllm_compare.txt)

---
[前篇](Day11_vLLM批量生成与性能评估.md) · [总目录](README.md) · [后篇](Day13_ONNX导出与模型接口.md)