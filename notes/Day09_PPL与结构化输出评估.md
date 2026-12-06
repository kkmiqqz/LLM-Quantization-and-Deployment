# Day 09：PPL与结构化输出评估

[前篇](Day08_Prefill_Decode与微批次基准.md) · [总目录](README.md) · [后篇](Day10_AWQ量化与共享权重加载.md)

## 一、实验内容与目的

性能提高后，还需要检查文本预测与任务输出是否改变。本篇解释同语料PPL和设备日志提取的评价方式，并区分信息提取、字段契约与原始JSON格式。

## 二、预备知识

### 2.1 从“回答变了”到“预测表现怎样”

模型变成Q8或Q4后，同一个问题的措辞可能变化。只看回答是否相同，无法完整判断损失；本篇采用两类检查：一类对固定真实文本计算预测指标，另一类对固定任务检查内容和格式。

前者使用**困惑度PPL（Perplexity）**。把一段真实文本按顺序送入模型，在每个计分位置查看模型给“真实下一个token”的概率：概率越高，表示这段真实内容对模型越不意外。

### 2.2 PPL公式怎样读

$$
\mathrm{PPL}=\exp\left(-\frac1N\sum_i\log p(x_i\mid x_{<i})\right).
$$

- $x_i$：文本中第$i$个真实token。
- $x_{<i}$：它之前的内容，即预测时允许使用的历史。
- $p(x_i\mid x_{<i})$：模型根据该历史给真实token的概率。
- $N$：实际参与计分的位置数量。

例如，若每个计分位置的真实token概率都为0.5，PPL为2；若都为0.1，PPL为10。这个例子只帮助读公式，不是本次模型的测量结果。

在同一文本、分词和计分条件下，PPL较低表示对这段文本的预测较好。它不是任务正确率，也不能把PPL增加百分比直接解释成模型能力下降百分比。

长文本还可能被工具切成**chunk，即处理片段**。每片包含多少上下文、哪些位置参与计分，需要按工具方式解释；输入上下文长度不自动等于$N$。

### 2.3 JSON格式检查为什么还要另做

**JSON**是程序之间常用的结构化数据表示，例如：

```json
{"device_id": "8848", "alarm_level": "CRITICAL"}
```

如果接口约定整个回答就是JSON对象，额外添加“下面是结果”或Markdown代码围栏，都会影响程序直接解析。上面这段用代码块展示语法；实际验收的是模型返回的原始字符串能否直接解析，而不是展示页面有没有围栏。

检查分三层：接口是否成功返回；完整回答能否解析为JSON对象；字段名、字段类型及值是否满足约定。约定这些结构的规则常称为**schema**。本实验没有通过解码器强制限定schema，而是观察自然语言提示下的实际输出。

所以，模型可以提取对设备ID，却没有满足原始格式要求；也可以生成合法JSON，但字段内容错误。需要把这些判断分别保存。

## 三、实验设计

PPL记录日期为2026-12-04，使用同一FP16 GGUF派生的Q8/Q4、同一5.5KB左右文本，f16KV，FA关闭，context512、batch512、ub128、4线程、全GPU卸载。实际只有2个chunk，属于小语料观察。

日志提取每档1次，温度0、seed42，不使用grammar或schema约束，保留完整原文。模型解释与格式失败均需记录，不用剥围栏后的内容代替原始回答。

## 四、操作步骤与核心指令

```bash
cd /root/rivermind-fs
./llama.cpp/build/bin/llama-perplexity \
  -m /root/rivermind-data/models/qwen-f16.gguf \
  -f data/ppl_text.txt -ngl 99 -t 4 \
  -c 512 -b 512 -ub 128 -ctk f16 -ctv f16 -fa off --chunks -1
```

另两档替换为`qwen-q8.gguf`、`qwen-q4.gguf`。`--chunks -1`处理可用的全部chunk，不保证语料充足；chunk内实际计分位置按工具实现，不能简单把上下文总长度当成全部目标token数量。

```bash
python3 scripts/quant_quality_json_raw.py \
  --repo /root/rivermind-fs \
  --model-dir /root/rivermind-data/models \
  --output "$PWD/results/quant_quality_json_$(date +%Y%m%d_%H%M%S)"
```

上述入口保留完整回答后直接检查JSON解析，不先剥离围栏。原文格式与后处理的区别见踩坑记录。

## 五、结果与分析

| 模型 | PPL | 工具报告的±项 | 相对FP16变化 |
| --- | ---: | ---: | ---: |
| FP16 | 13.4817 | 1.56765 | — |
| Q8_0 | 13.5357 | 1.57742 | +0.40% |
| Q4_K_M | 14.7094 | 1.74695 | +9.11% |

Q8点估计接近FP16，Q4更高。但只有2个chunk，工具的±项不是多次重跑标准差，也不是模型差值置信区间，不能用误差条重叠判定无损。PPL增加9.11%不表示任务质量损失9.11%，更不存在“10%以内都可接受”的通用标准。

| 模型 | 信息值人工检查 | 原始格式 | 严格JSON |
| --- | --- | --- | --- |
| FP16 | 设备8848、CRITICAL、故障原因均与日志一致 | 中文键名对象，外包代码围栏 | 否 |
| Q8_0 | 同上 | 中文键名对象，外包代码围栏 | 否 |
| Q4_K_M | 同上 | 英文键名对象，外包代码围栏 | 否 |

三档接口均成功、正常结束，但完整回答都不能直接解析。原自动记录中的字段匹配为`None`，即解析失败后未判定，不是已证明字段全错。人工观察不改写自动结果。

Q4输出`device_id/alarm_level/fault_reason`，提示并未通过明确schema锁死键名，所以这个单例不足以证明Q4造成字段契约退化；更不能凭单例给出普遍质量保证。

## 六、踩坑记录

`day09_quality_test.py`会删除代码围栏后提取JSON片段。用该片段代替完整回答评价，会把“经后处理可解析”误当成“原始输出符合JSON契约”。解决方法是保留原文，先直接解析，再独立判断字段和值；解析失败记为未通过，后续字段检查记为未判定。

PPL也需要按同一文件、分词与上下文设置计算；参数或计分条件不完整的摘要不能直接与本表拼接。

## 七、实验结论与适用边界

在该小语料上Q8更接近FP16，Q4体现更明显的PPL代价。三档都提取到了日志信息，却没有满足原生JSON格式。设备选择要结合目标任务，而不是只凭PPL或单次提取宣布某档“完美首选”。

## 八、数据与代码

- 文本：[ppl_text.txt](../data/ppl_text.txt)；早期处理脚本：[day09_quality_test.py](../scripts/day09_quality_test.py)。
- 严格原文脚本：[quant_quality_json_raw.py](../scripts/quant_quality_json_raw.py)。
- PPL日志：[原始FP16日志](../results/quant_quality_ppl_20261204_045759/ppl_f16.log)、[Q8日志](../results/quant_quality_ppl_20261204_045759/ppl_q8.log)、[Q4日志](../results/quant_quality_ppl_20261204_045759/ppl_q4.log)。
- 完整原始JSON结果：[summary.json](../results/quant_quality_json_20261204_050326/summary.json)。
- 后续统一验收：[Jetson Day06](Jetson_Day06_KV容量与质量验收.md)。
