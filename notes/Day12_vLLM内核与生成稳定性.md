# Day 12：vLLM内核与生成稳定性

[前篇](Day11_vLLM批量生成与性能评估.md) · [总目录](README.md) · [后篇](Day13_ONNX导出与模型接口.md)

## 一、实验内容与目的

对同一份AWQ权重检查不同执行路径，并观察固定输入的重复生成行为。性能优化除了看速度，还需要确认实际启用的内核、输出行为与测量条件。

| 实验 | 操作 | 目的 |
| --- | --- | --- |
| 执行路径对照 | 原始AWQ Eager、Marlin Eager、Marlin CUDA Graph | 检查加载、图捕获和固定提示生成 |
| 重复生成 | 相同输入ID、温度0，连续请求 | 检查回答和结束方式的重复性 |

## 二、预备知识

### 2.1 内核、CUDA Graph与显存预算

前面的一次矩阵乘，在GPU上需要由具体程序执行。这类底层GPU计算程序常称为**计算内核（Kernel）**；同一个数学操作可以有不同内核实现。更换内核是在改变计算的执行方式，不是重新训练模型，也不等于改变问题文本。

Marlin是低位宽矩阵运算实现。执行路径改变可能影响计算布局、调度和数值行为，不能把它解释为“彻底没有反量化成本”。

CUDA Graph通过捕获和重放兼容的GPU执行流程减少部分提交开销。`enforce_eager=False`表示允许使用，实际是否完成捕获还需看日志；它不会消除全部CPU调度。

`gpu_memory_utilization`是引擎的显存预算参数，预算还涉及KV池、激活、工作区与图等。GPU KV块多意味着当前布局下可分配更多缓存槽位，不直接代表更多用户能满足时延要求。

### 2.2 贪心、分数与重复性

温度0下按当前分数选择最高候选。只有分数计算及其他条件足够一致，输出才有条件保持一致；固定seed并不替代对实际输出的检查。

例如“固定”后面，“点”与“精度”可能得分接近。一次选择改变后，后续历史随之改变，完整回答和长度都可能分叉。要比较分数，必须对齐**输入与已生成前缀**，不能把不同历史下的分数差直接算成数值误差。

即便前缀token相同，KV中的浮点值也未必逐元素相同；分数观察只记录当前边界，不能直接定位内部某个算子。

## 三、实验设计

| 项目 | 条件 |
| --- | --- |
| 设备与引擎 | RTX3090，vLLM0.5.4 |
| 权重 | 同一份共享名称适配后的AWQ检查点，张量数据未重新量化 |
| 共同设置 | FP16激活、上下文512、max_num_seqs4、预算0.4、seed42、关闭前缀缓存 |
| 固定提示 | 3道算术、设备编号提取、模型量化解释；输出上限64，温度0 |
| 路径 | 原始AWQ Eager、Marlin Eager、Marlin Graph；独立进程加载 |
| 重复性对照 | 原始AWQ与Marlin均用Eager，每个内核先运行算术检查，再自然生成5次 |

结果记录日期为2026-12-04。执行模式与重复生成结果分别保留，便于检查一次固定提示通过后，后续请求是否仍表现一致。

## 四、操作步骤与核心指令

### 4.1 执行路径与固定提示

原始AWQ路径见Day10。Marlin的两个运行模式为：

```bash
cd /root/rivermind-fs
for mode in eager graph; do
  python3 scripts/day12_awq_kernel_check.py \
    --model-dir /root/rivermind-data/models/qwen-awq-tiedfix \
    --output "$PWD/results/day12_kernels/${mode}_$(date +%Y%m%d_%H%M%S)" \
    --mode "$mode"
done
```

这里的Eager表示vLLM不使用CUDA Graph，不等于Transformers的`attn_implementation="eager"`。两者在不同层次控制执行方式。

## 五、结果与分析

### 5.1 固定提示的功能观察

三条路径都完成五项生成；三道算术严格匹配正确，编号提取添加了多余文本，量化解释只写了一句话。三种路径的五项输出ID完全一致，Marlin Graph日志确认捕获完成。

这说明这些路径在该组请求中可以生成，并不保证任意后续请求都逐token一致，也不能据图捕获成功宣告已测出性能收益。

### 5.2 重复生成

| 项目 | 原始AWQ Eager | Marlin Eager |
| --- | --- | --- |
| 自然生成5次的输出长度 | 33、33、33、33、33 | 64、33、64、33、33 |
| 不同完整token序列数 | 1 | 3 |
| 正常EOS停止 | 5/5 | 3/5 |
| 达到64-token上限 | 0/5 | 2/5 |

Marlin的回答仍与量化主题相关，但有的回答扩展并被截断。这里的2/5是当前五次观察，不是已经估计出的长期失败率；达到长度上限也不是API调用失败。

## 六、踩坑记录

### 6.1 只看到程序报错，没有先保存原始回答

自然生成计时中，一次预热输出60 token，随后输出33 token，再一次达到64-token上限。测量脚本先检查`finish_reason`并抛错，最初没有留下触发条件的完整文本。

处理顺序改为：先保存完整回答、ID、特殊标记、结束原因，再判断是否满足当前基准协议。由此确认这次是长度截断与序列变化，不是连续ID0故障复发。增加长度上限可能让回答继续完成，却不能解释同输入为何分叉，因此另外进行重复性对照。

### 6.2 同一输入为何分叉：对齐前缀观察分数

为区分历史文本变化与分数本身的变化，加入原样返回logits的观察回调。两种内核各执行5次观察请求，记录首步和已观察到的第17步分叉位置：

```bash
for kernel in awq awq_marlin; do
  python3 scripts/day12_awq_repeatability.py \
    --reference-dir results/day12_kernels/20261204_113858_stopping \
    --model-dir /root/rivermind-data/models/qwen-awq-tiedfix \
    --kernel "$kernel" \
    --output "$PWD/results/day12_kernels/${kernel}_$(date +%Y%m%d_%H%M%S)"
done
```

`--reference-dir`提供已保存的同输入分叉样本；脚本从真实输出确定共同前缀和分叉位置，不预先认定某个候选必须正确。自然生成保持64-token上限；观察请求只走到第17步，出现`length`是预设终点。

自然生成与分数观察分别保存。回调把分数复制到CPU后原样返回；这会改变执行时序，带观察的请求不用于性能测量。

| 观察位置 | 原始AWQ | Marlin |
| --- | --- | --- |
| 首步，输入相同的5次观察 | 相对首次分数最大绝对差0 | 相对首次最大绝对差5.85546875 |
| 第17步，前缀匹配的观察次数 | 5 | 4；另1次已在前面分叉 |
| 第17步，相同前缀下相对首个同前缀记录的最大绝对差 | 0 | 3.21484375 |
| 所观察分数中的NaN/±Inf | 均未出现 | 均未出现 |

原始AWQ第17步的最高候选为“点”21.8125，其次为“精度”21.78125，差0.03125，五次相同。Marlin同前缀观察中的两者差距有0.03125、0.15625、0.21875、0.46875等变化。

**首步分数也发生变化**，说明不能把全部差异归为后续文字历史不同。另一方面，第17步有一条记录的前缀已不同，应排除出同前缀比较。上述最大差是相对首个对应前缀记录的差，不是遍历全部样本对得到的最大两两差。

本实验支持“当前Marlin执行路径存在重复输出与分数变化”。它没有定位第一个变化的内部张量，也没有证明是某个CUDA算子、归约顺序、数据竞争或硬件故障；不能把3.21的差异笼统说成已证实的微小舍入误差。

### 6.3 把多个配置一起改变，无法归因单项收益

内核探索中还保留了以下执行记录：

| 设置 | 源模型实际精度 | AWQ路径 | 显存预算 | 源模型四请求吞吐 | AWQ四请求吞吐 |
| --- | --- | --- | ---: | ---: | ---: |
| Eager | BF16 | 原始AWQ | 0.8 | 289.80 | 283.51 |
| Graph | BF16 | Marlin | 0.4 | 550.51 | 714.07 |

吞吐单位为token/s。两轮同时改变Graph、内核和显存预算，且该批次未保存可验收的完整回答；这些记录不能证明某一项独立加速，也不进入有效部署性能主表。714.07是四条请求的合计值，不能写成单条生成速度。

源模型的脚本变量虽叫FP16，运行日志实际是BF16；解释应以有效配置为准。相同问题也适用于KV池：某轮KV块多38%，不等于已经测得服务并发提高38%。

### 6.4 固定提示通过，不等于重复性与任务质量都通过

五项功能观察中各内核输出一致，但更长的重复请求序列暴露出差异。功能连通、任务符合、重复性与性能是不同维度：算术答对不能替代格式契约，图捕获完成不能替代速度测量，观察位置没有NaN也不能代替整个计算链的有限性检查。

## 七、实验结论与适用边界

在本次软件、权重与GPU组合下，原始AWQ内核在所测重复请求中保持一致；Marlin路径出现输出与分数变化，内部原因未定位。因此[Day11](Day11_vLLM批量生成与性能评估.md)使用原始AWQ内核完成可解释的性能比较，Marlin记录作为当前部署边界保留。

本实验没有完成Marlin的有效性能消融，不报告其稳定加速倍数；也不把本次现象推广为其他版本、其他设备或所有量化内核的共同问题。

## 八、数据与代码

- 内核生成：[day12_awq_kernel_check.py](../scripts/day12_awq_kernel_check.py)；[Eager结果](../results/day12_kernels/20261204_111454_generation/eager/summary.json)、[Graph结果](../results/day12_kernels/20261204_111454_generation/graph/summary.json)。
- 重复性脚本：[day12_awq_repeatability.py](../scripts/day12_awq_repeatability.py)。
- 无分数观察的自然生成：[AWQ](../results/day12_kernels/20261204_114908_repeatability/awq/natural_outputs.json)、[Marlin](../results/day12_kernels/20261204_114908_repeatability/awq_marlin/natural_outputs.json)。
- 逐步分数与摘要：[AWQ](../results/day12_kernels/20261204_114908_repeatability/awq/summary.json)、[Marlin](../results/day12_kernels/20261204_114908_repeatability/awq_marlin/summary.json)。完整分数数组以NPZ保存在各自目录。
- 长度与原文记录：[raw_generation_006.json](../results/day12_kernels/20261204_113858_stopping/raw_generation_006.json)；对照表：[repeatability_summary.csv](../results/day12_kernels/repeatability_summary.csv)。
- 多变量执行记录：[day12_vllm_compare.txt](../results/day12_vllm_compare.txt)，仅用于本篇计量踩坑分析。
