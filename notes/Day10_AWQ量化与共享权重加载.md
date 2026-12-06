# Day 10：AWQ量化与共享权重加载

[前篇](Day09_PPL与结构化输出评估.md) · [总目录](README.md) · [后篇](Day11_vLLM批量生成与性能评估.md)

## 一、实验内容与目的

使用AWQ生成低位宽权重，并通过vLLM执行中文问答。实验依次检查模型表示、文件加载和基本生成行为，为后续批量性能比较准备同源模型。

| 实验 | 操作 | 目的 |
| --- | --- | --- |
| AWQ量化 | 对同一Qwen源模型生成W4A16权重 | 观察文件表示与存储变化 |
| 权重检查 | 读取张量类型、形状和非有限值 | 检查文件中实际保存了什么 |
| 基础生成 | 算术、编号提取和中文解释 | 区分加载成功、生成有效与指令符合 |

## 二、预备知识

Day07已经用GGUF完成了一条量化路线。本篇探索AWQ与vLLM的组合：量化后的表示、加载规则及执行内核属于另一套工具链，不能仅因都叫‘4-bit’就互换文件。

AWQ会利用**校准**信息：让模型处理代表性输入，观察层内激活等数值，再据此选择量化缩放策略。这里的激活是Day01中的输入相关中间结果；校准输入不是本次用户问题的答案表，分组大小也不是校准样本数量。

### 2.1 AWQ压缩的是哪些数据

AWQ全称为Activation-aware Weight Quantization，即利用激活信息的权重量化。它利用校准时的激活分布选择缩放策略，以降低权重量化对输出的影响。缩放前的等价变换可保持线性关系，但离散量化仍会引入误差，不能称为无损转换。

本实验采用W4A16：主要线性层的权重以4-bit形式表示，激活路径使用FP16。分组尺度、零点、偏置、归一化参数以及未量化的大矩阵仍需保存，所以整个文件不会恰好缩小到原来的四分之一。Safetensors中的INT32张量是打包容器，不代表每个量化权重都使用32 bit。

AWQ是量化方法，`awq`和`awq_marlin`是运行时的具体执行路径。改变内核不等于重新训练或重新量化模型。

### 2.2 vLLM负责什么

vLLM是推理引擎：加载模型后，组织请求、KV缓存和底层计算。离线接口`LLM.generate`可以一次提交多条输入，并返回各条请求的输出；它与把模型包装为HTTP服务是不同的调用层次。

本篇用到的`Eager`表示不使用CUDA Graph的执行模式，并不表示关闭GPU。`dtype="half"`表示FP16；`gpu_memory_utilization`用于规划引擎GPU显存预算，不是GPU利用率百分比。

权重和配置保存后的模型目录也常称为检查点（Checkpoint）。接下来需要确认的不仅是文件能读，还包括目录中保存的参数名与引擎准备加载的参数是否对应。

### 2.3 输入与输出为什么会共享权重

输入词嵌入把token ID映射成向量；输出层把隐藏向量映射成词表分数。模型配置`tie_word_embeddings=True`时，两者共用同一份矩阵。

检查点可以只保存这份矩阵的一种名称，以避免重复占用空间；加载器则必须把该名称正确对应到共享参数。**保存值正确与加载规则兼容，是两项不同检查。** 加载时需要核对文件名称与引擎参数的对应关系。

## 三、实验设计与口径

| 项目 | 设置 |
| --- | --- |
| 设备与运行环境 | RTX3090，Python3.10.14，PyTorch2.4.0+cu121，vLLM0.5.4，Transformers4.51.3 |
| 工具记录 | 检查环境安装AutoAWQ0.2.7.post2；检查点未保存完整导出工具锁 |
| 源模型 | Qwen2.5-1.5B-Instruct；本地HF文件以BF16保存 |
| 量化设置 | 4 bit、group_size=128、zero_point=True、GEMM布局 |
| 功能检查 | 原始AWQ内核、FP16激活、Eager，温度0、seed42 |
| 上下文与请求 | max_model_len=512，max_num_seqs=4，关闭前缀缓存 |
| 生成预算 | 每条最多64 token，允许EOS自然结束 |
| 用例 | 3道算术题、1条设备编号提取、1条模型量化解释 |

量化入口使用工具默认校准配置，没有显式锁定校准样本及其版本。本实验据此记录实际配置，不把分组大小128解释成“128条校准数据”。结果记录日期为2026-12-04，完整环境与参数随JSON保存。

## 四、操作步骤与核心指令

### 4.1 检查环境与生成权重

在AWQ/vLLM专用环境中执行。已有模型可直接进入权重检查，避免重复写入同一个输出目录。

```bash
cd /root/rivermind-fs
python3 -c "import torch,vllm; print(torch.__version__,vllm.__version__)"
python3 scripts/day10_awq_quant.py
```

量化代码读取`models/qwen-hf`并写入`models/qwen-awq`；运行前确认输入与输出目录，已有权重应先保留。模型文件不随代码仓库分发。

### 4.2 读取张量与执行固定提示

```bash
python3 scripts/day10_awq_weights.py \
  --hf-dir /root/rivermind-data/models/qwen-hf \
  --awq-dir /root/rivermind-data/models/qwen-awq \
  --output "$PWD/results/day10_awq/weights_$(date +%Y%m%d_%H%M%S)"

python3 scripts/day10_awq_function.py \
  --model-dir /root/rivermind-data/models/qwen-awq-tiedfix \
  --output "$PWD/results/day10_awq/generation_$(date +%Y%m%d_%H%M%S)" \
  --mode eager
```

`qwen-awq-tiedfix`是本实验适配共享权重名称后生成的独立目录；若刚完成量化，先按踩坑记录中的检查条件确认是否需要创建该目录。不能对所有AWQ模型机械改名。

检查脚本保存聊天模板、实际输入ID、输出ID、完整回答、结束原因及严格匹配结果。三道算术题有确定答案；设备提取要求只输出`JETSON-07`；解释题需要人工检查内容和“两句话”的格式要求。

## 五、结果与分析

### 5.1 文件表示与大小

| 检查项 | HF源权重文件 | AWQ权重文件 |
| --- | ---: | ---: |
| 权重文件大小 | 2944.44MiB | 1094.63MiB |
| 张量数 | 338 | 730 |
| 浮点张量 | 338个BF16 | 338个FP16 |
| 打包整数张量 | 0 | 392个INT32 |
| 已存浮点值含NaN/Inf的张量数 | 0 | 0 |

在本次文件范围内，AWQ约为源权重文件的37.18%，减小约62.82%，约缩小到1/2.69。源文件的BF16与后续FP16执行精度应区分；这里比较的是磁盘文件，不是完整进程显存。

196个尺度张量均未发现NaN、Inf、零尺度或负尺度。静态扫描能排除这些已存值异常，仍不能证明整数打包解释、参数映射和运行时计算全部正确。

### 5.2 基础生成行为

| 用例 | 原始AWQ内核的回答 | 评价 |
| --- | --- | --- |
| 1+1 | `2` | 严格匹配通过 |
| 7乘8 | `56` | 严格匹配通过 |
| 12减5 | `7` | 严格匹配通过 |
| 只输出设备编号 | `设备编号：JETSON-07`，另输出功耗模式 | 含所需信息，但未满足只输出编号 |
| 用两句话解释量化 | 解释了浮点到固定点、资源消耗与效率 | 内容相关，但只输出一句话 |

五条请求均自然结束，没有再出现全为ID0的输出。四项自动严格检查通过3项，另有一项人工检查；这不构成通用质量准确率，也不能写成“五题全部满足指令”。

同组固定提示在Marlin Eager与CUDA Graph路径上也完成生成，三种路径的五项输出ID完全一致。这只是该组功能观察；重复请求的稳定性另在[Day12](Day12_vLLM内核与生成稳定性.md)验证。

## 六、踩坑记录：能加载，却只输出感叹号

### 6.1 现象与排查依据

模型可以加载，生成调用也能返回，但五条不同问题都输出64个`!`并达到长度上限。切换原始AWQ、Marlin和CUDA Graph均未消除该现象。

在同一vLLM环境中，对同一数学提示检查首步分数：

| 路径 | 首步151936个词表分数 | 生成token |
| --- | --- | --- |
| 源模型BF16 | 全部有限，最大值28.375 | ID17，`2` |
| 源模型FP16 | 全部有限，最大值28.234375 | ID17，`2` |
| AWQ FP16 | 全部为0，无NaN/Inf | ID0，`!` |

全零分数在本次贪心选择中落到ID0，解释了感叹号输出。它与另一条HF FP16 eager路径的NaN现象不同，不能仅凭相同的`!`外观共用根因。

进一步检查权重名称与当前安装的加载源码：

| 项目 | HF源文件 | AWQ文件 |
| --- | --- | --- |
| 共享矩阵名称 | `model.embed_tokens.weight` | `lm_head.weight` |
| `tie_word_embeddings` | `True` | `True` |

而vLLM0.5.4的Qwen2实现同时包含：

```python
if config.tie_word_embeddings:
    self.lm_head = self.model.embed_tokens

# load_weights内部
if self.config.tie_word_embeddings and "lm_head.weight" in name:
    continue
```

这份AWQ文件只保存了会被跳过的名称，输入与输出共用的矩阵因而没有从检查点加载。`trust_remote_code=True`不会修正这种映射，也不是聊天模板的替代参数。

### 6.2 解决：适配名称，保持张量数据不变

对独立副本将`lm_head.weight`改为`model.embed_tokens.weight`，原模型保留：

```bash
python3 scripts/day10_awq_shared_weights.py \
  --source /root/rivermind-data/models/qwen-awq \
  --destination /root/rivermind-data/models/qwen-awq-tiedfix
```

该脚本要求目标目录尚不存在，且只支持本实验检查过的单文件AWQ布局。它修改Safetensors头中的名称，按块复制张量数据，并校验数据区SHA256和文件结构；没有重新量化，没有修改模型配置。

修改后仍为730个张量，数据区共1,147,724,800B。源文件与副本的数据区哈希相同；整个文件哈希因头信息变化而不同，这是预期现象。相同提示和原始AWQ内核下，三道算术题恢复正确，中文回答恢复。

“加载规则跳过唯一名称”加上“只改名称即可恢复”的对照，支持本次故障源于共享权重保存名称与加载规则不兼容。这个结论针对这份检查点及该版本加载器，不推广成AWQ算法本身失效。

### 6.3 异常输出时的吞吐为何不进入性能结论

连续感叹号状态下曾打印212.42和2902.20token/s；当时还把输出上限当成实际生成数。异常内容与不完整计量不能证明有效服务能力。有效计数取返回ID长度，性能结果由[Day11](Day11_vLLM批量生成与性能评估.md)的完整测量给出。

## 七、实验结论与适用边界

完成了AWQ权重生成、静态检查、加载适配与固定提示生成。文件明显缩小，功能检查恢复；严格格式要求仍有失败。部署验证必须同时核对文件表示、参数映射、实际输出和计时口径，不能以“文件能读、调用不报错”替代完整验收。

## 八、数据与代码

- 量化：[day10_awq_quant.py](../scripts/day10_awq_quant.py)；权重检查：[day10_awq_weights.py](../scripts/day10_awq_weights.py)。
- 生成检查：[day10_awq_function.py](../scripts/day10_awq_function.py)；五项原始结果：[summary.json](../results/day10_awq/20261204_110929_shared_weights/default_eager/summary.json)。
- 权重清单：[HF](../results/day10_awq/20261204_104418_weights/check/hf_tensors.json)、[AWQ](../results/day10_awq/20261204_104418_weights/check/awq_tensors.json)。
- 首步诊断：[day10_awq_logits.py](../scripts/day10_awq_logits.py)；三路径记录：[comparison.json](../results/day10_awq/20261204_105214_logits/comparison.json)。
- 实际加载源码摘录：[loader_check.txt](../results/day10_awq/20261204_110430_loader/loader_check.txt)。
- 名称适配：[day10_awq_shared_weights.py](../scripts/day10_awq_shared_weights.py)；数据一致性记录：[tied_weight_repair.json](../results/day10_awq/20261204_110929_shared_weights/tied_weight_repair.json)。
- 原理：[AWQ作者实现](https://github.com/mit-han-lab/llm-awq)；异常终端记录：[day10_AWQ_vLLM.txt](../results/day10_AWQ_vLLM.txt)。
