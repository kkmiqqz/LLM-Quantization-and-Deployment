# Jetson Day 06：KV 容量、功能一致性与量化质量验收

[前篇](Jetson_Day05_ORT调优与长输入资源.md) · [总目录](README.md)

## 一、实验内容与目的

部署验收需要同时回答三个问题：内存分配是否符合预期、推理链路是否保持源模型行为、输出是否满足任务要求。仅有速度和“程序成功运行”不足以覆盖这三个问题。

| 实验 | 主要条件 | 目的 |
| --- | --- | --- |
| KV 容量预分配 | 相同短请求，上下文容量 512 / 2048 / 4096 | 区分配置容量、有效历史长度与实际分配内存 |
| ORT 图优化功能对照 | FP16 ONNX，OFF / ALL，8条固定提示 | 检查性能优化前后的生成行为是否一致 |
| 源模型参照 | 3090 上 HF FP16，与 Jetson ORT 使用相同输入 token | 检查导出及部署后的固定用例输出是否保持一致 |
| Q4 HTTP 功能验收 | Jetson 单槽服务，10条固定提示 | 分开检验接口、任务内容和格式要求 |
| 三档量化质量 | 3090 上 FP16 / Q8_0 / Q4_K_M | 用同一文本的 PPL 和同一日志提取任务观察量化后的行为 |

实验记录来自2026年12月3—4日；前一篇讨论性能，本篇集中检查容量与功能。

## 二、预备知识

### 2.1 三种“正确”需要分别检查

到这里已经有两条部署链路。验收时需要分别问：调用有没有成功？换一种实现后行为是否相同？回答是否满足任务要求？例如两个实现都多输出了解释，既可能完全一致，也可能同时违反‘只输出编号’。

| 检查层次 | 通过意味着什么 | 仍不能说明什么 |
| --- | --- | --- |
| 接口与执行 | 模型成功加载、前向完成、HTTP返回可解析 | 回答是否正确、格式是否符合要求 |
| 实现一致性 | 相同输入下，源模型与部署模型得到相同输出 | 两个模型是否共同答错，以及其他输入是否一致 |
| 任务符合性 | 回答内容、字段和格式满足当前用例要求 | 在真实任务分布上的总体准确率 |

同一个答案可以“源模型与 ORT 完全一致”，同时“不符合只输出设备编号的要求”。这两种判断并不矛盾。

### 2.2 上下文容量与有效 KV 长度

单槽服务中，`-c` 指定上下文容量，需容纳输入与生成历史。对于本模型的 FP16 KV：

$$
M_{\mathrm{KV}}(C)=28\ \mathrm{KiB/token}\times C.
$$

llama.cpp 可以按配置容量预分配 KV buffer。即使短请求只使用几十个 token，把容量从 512 增至 4096 也可能增加已分配的 KV 内存。它与 [Jetson Day05](Jetson_Day05_ORT调优与长输入资源.md) 中“按实际历史长度计算 ORT 逻辑 KV”是两个不同口径。

进程 RSS 是驻留物理内存的统计，不能当成独立 GPU 显存用量；Jetson 的 CPU 与 GPU 共用 DRAM，RSS 也不覆盖所有共享或 GPU 分配。系统 `MemAvailable` 则用于估计可供新任务使用的内存，不等于 `MemFree`。

### 2.3 PPL 的意义与限制

困惑度使用真实文本的下一个 token 概率计算：

$$
\mathrm{PPL}=\exp\left(-\frac{1}{N}\sum_{i=1}^{N}\log p(x_i\mid x_{<i})\right).
$$

同一文本、相同分词与评估条件下，PPL 越低表示模型对这段文本的预测越好。它不是回答任务准确率，也不能把“PPL 增加 9%”解释成“模型能力下降 9%”。小语料的结果尤其需要限制适用范围。

## 三、实验设计与判定口径

### 3.1 两个平台的分工

| 项目 | Jetson | RTX 3090服务器 |
| --- | --- | --- |
| 主要工作 | ORT部署验证、Q4服务与KV容量 | HF源模型参照、三档GGUF质量对照 |
| 模型与运行时 | ORT 1.24.0 FP16；llama.cpp Q4_K_M | PyTorch 2.4.0+cu121、Transformers 4.51.3；llama.cpp |
| 设备条件 | Orin NX 8GB，20W / ID 3 | RTX 3090，24GB显存 |
| KV设置 | 本轮均为FP16 | GGUF对照均为FP16 |

3090 质量评估记录的 llama.cpp 提交为 `f477f795cb071baf5b8af6488378366a72034ac4`。Jetson 的构建显示 `unknown`，用运行参数和已保存的二进制 SHA256 识别，不能假定两平台源码完全相同。

### 3.2 功能对照的固定条件

ORT OFF / ALL 使用相同8条提示、贪心选词、strict mode=1、4线程、忙等关闭。源模型参照使用保存的同一批完整提示 token，FP16、SDPA、无采样；生成期间检查下一 token 的 logits 是否有限，不以替换 NaN 的方式继续生成。

Q4 HTTP 验收单独使用上下文容量2048、单槽、4线程、`-b 512 -ub 128`、K/V为FP16、Flash Attention关闭。请求温度为0、seed为42、禁用提示缓存；不加JSON grammar或schema，不清理模型回答中的Markdown。

**两条链路不能直接比较“正确率”。** Q4 HTTP 测试有10题，其中8题自动判断；ORT有8题，其中6题自动判断。服务端槽记录还显示 Q4 的 `repeat_penalty` 约为1.1，而直接ORT/HF参照没有这项惩罚。这类惩罚会在选词前调整分数，因此即使温度为0，也可能改变贪心选出的token。聊天模板、推理实现也不完全相同，不能把两个通过率的差异归因于量化位数。

### 3.3 质量判断规则

算术、设备提取、选择题和短/长上下文采用固定目标；要求只输出指定内容时，多写前缀或解释也判为不符合。JSON对**完整原始回答**直接解析，不能先剥掉代码围栏再当成原生JSON成功。两条概念解释另作人工检查，不混入自动通过率。

PPL使用同一份约5.5KB的文本、`context=512`，实际处理2个chunk。JSON日志提取则每种精度各请求1次，属于固定案例检查，不是完整质量基准。

## 四、操作步骤与核心指令

### 4.1 Jetson：容量与HTTP功能检查

检查在没有其他 `llama-server` / `llama-bench` 推理任务运行时执行。脚本为每个容量单独启动服务，先保存模式、模型和二进制信息，再测相同短请求；之后单独启动2048容量服务执行10条固定提示。

```bash
sudo -v
sudo nvpmodel -q

python3 "$HOME/qwen-jetson/scripts/jetson_day6_capacity_quality.py" \
  --output "$HOME/qwen-jetson/results/day6_capacity_quality/check_$(date +%Y%m%d_%H%M%S)"
```

核心服务参数如下，脚本自动选择本机端口：

```bash
./build/bin/llama-server \
  -m "$HOME/qwen-jetson/models/qwen-q4.gguf" \
  -ngl 99 -dev CUDA0 -t 4 \
  -b 512 -ub 128 -c 2048 -np 1 \
  -ctk f16 -ctv f16 -fa off \
  --host 127.0.0.1 --port 8080 -lv 5
```

`/slots` 接口用于查询槽的实际上下文容量；`-lv 5` 增加日志细节以观察分配过程。该轮日志较详细，单次HTTP耗时不用于替代前面的重复性能基准。容量对照只把 `-c` 改为512、2048、4096，其他主要配置保持一致。

### 4.2 Jetson：图优化前后的固定用例

```bash
"$HOME/qwen-jetson/venvs/ort/bin/python" -u \
  "$HOME/qwen-jetson/scripts/jetson_day5_ort_validate.py" \
  --output "$HOME/qwen-jetson/results/day5_ort/validate_$(date +%Y%m%d_%H%M%S)"
```

脚本分别执行OFF与ALL，保存实际提示词、输入token、输出token及任务判断。比较使用完整生成ID序列，包含EOS；不能仅靠肉眼看中文回答相同。

### 4.3 3090：源模型参照

```bash
cd /root/rivermind-fs

python3 -u scripts/jetson_day5_hf_reference.py \
  --model-dir /root/rivermind-data/models/qwen-hf \
  --cases /root/rivermind-data/jetson_day5_validate_cases.json \
  --output "$PWD/results/jetson_day5_hf_reference_sdpa_$(date +%Y%m%d_%H%M%S)"
```

参照脚本的关键要求是**实际模型加载参数**，不是结果目录名：

```python
model = AutoModelForCausalLM.from_pretrained(
    model_dir, torch_dtype=torch.float16,
    attn_implementation="sdpa", local_files_only=True,
)
assert model.config._attn_implementation == "sdpa"
```

有效运行还为语言模型输出头注册了有限性检查钩子，遇到非有限logits立即停止。参照使用部署测试保存的提示token，并核对本地tokenizer能否得到相同输入；不能另换一套聊天模板再把输出差异直接归因于ONNX导出。

### 4.4 3090：PPL与原始JSON输出

三档PPL使用相同参数，核心命令为：

```bash
./llama.cpp/build/bin/llama-perplexity \
  -m /root/rivermind-data/models/qwen-f16.gguf \
  -f data/ppl_text.txt \
  -ngl 99 -t 4 -c 512 -b 512 -ub 128 \
  -ctk f16 -ctv f16 -fa off --chunks -1
```

另两档只替换为 `qwen-q8.gguf` 和 `qwen-q4.gguf`。`--chunks -1` 表示处理可用的全部chunk，**不表示语料足够大**；本次实际只有2个chunk，也不能简单说1024个token都作为独立目标参与计分。

```bash
python3 scripts/quant_quality_json_raw.py \
  --repo /root/rivermind-fs \
  --model-dir /root/rivermind-data/models \
  --output "$PWD/results/quant_quality_json_$(date +%Y%m%d_%H%M%S)"
```

JSON脚本保存服务请求、原始响应和未处理的回答，区分“接口成功”“完整回答可解析为JSON对象”“字段与值匹配”。若完整回答无法解析，字段匹配应为未判定，不能直接记成字段错误。

## 五、实验结果与分析

### 5.1 KV容量：分配与理论一致

三档服务均确认29/29层卸载到GPU、单槽实际容量与配置一致；同一短请求输入38 token、输出30 token，缓存命中为0。

| 配置容量 / token | 日志KV / MiB | 理论KV / MiB | 进程RSS中位数 / MiB | 系统可用内存中位数 / MiB |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 14.00 | 14.00 | 1662.25 | 3146.44 |
| 2048 | 56.00 | 56.00 | 1704.32 | 3095.11 |
| 4096 | 112.00 | 112.00 | 1772.08 | 3023.46 |

![配置容量与KV分配](../results/jetson_day56_20261204/kv_capacity.png)

容量从512增至4096，日志KV增加 **98 MiB**，与理论完全对应。即使请求很短，服务仍为配置容量分配了KV buffer。这补齐了“有效历史KV线性增长”之外的部署含义：**服务预留容量会影响实际内存预算。**

RSS增加约109.84 MiB，系统可用内存中位数减少约122.97 MiB；它们不要求严格等于98 MiB，还受其他分配、共享内存统计和后台状态影响。这些中位数来自短请求后的5次间隔采样，不是对整机进入长期稳态的证明。

### 5.2 ORT与源模型：8题生成序列保持一致

| 用例 | HF FP16 SDPA与ORT一致 | ORT OFF与ALL一致 | 任务检查 |
| --- | --- | --- | --- |
| 中文加法 | 是 | 是 | 输出2，通过 |
| 中文乘法 | 是 | 是 | 输出56，通过 |
| 英文减法 | 是 | 是 | 输出7，通过 |
| 设备编号提取 | 是 | 是 | 多出“设备编号：”前缀，不符合格式 |
| JSON格式 | 是 | 是 | 包含Markdown围栏，不符合原始JSON要求 |
| KV选择题 | 是 | 是 | 输出A；正确选项为B，不通过 |
| 量化解释 | 是 | 是 | 人工检查 |
| KV解释 | 是 | 是 | 人工检查 |

最终有效的HF参照为 `jetson_day5_hf_reference_sdpa_20261204_042139`。在相同提示token下，它与ORT的完整输出ID一致 **8/8**；ORT的OFF和ALL也一致 **8/8**。有限性检查未使该有效运行中止。

这支持当前导出与部署链路在这8条贪心生成用例中保持了源模型行为。设备提取、JSON与KV选择题的失败也在源模型中出现，不能直接归咎于ORT图优化或导出。

但输出一致不证明所有输入的logits数值等价，更不代表模型能力合格。8题中6项可自动判断，ORT两种配置均通过 **3/6**；这是固定用例结果，不是泛化准确率。

两项人工检查中，量化解释基本表达了降低数值精度以减少资源需求，但没有按“两句话”完整作答，表述也偏简化。KV回答把作用笼统写成加速“训练和推理”，未说清缓存的是历史token各层注意力的K/V；它不能作为概念解释正确的示范答案。

### 5.3 Q4 HTTP：10次接口成功，自动要求符合5/8

| 用例 | 主要输出 | 判断 |
| --- | --- | --- |
| 中文加法 | `2` | 通过 |
| 中文乘法 | `56` | 通过 |
| 英文减法 | `7` | 通过 |
| 设备提取 | 设备与功耗的说明列表，并附加解释 | 不符合只输出编号的要求 |
| JSON格式 | 围栏包裹的JSON对象 | 不符合完整回答直接解析要求 |
| KV选择题 | `B` | 通过 |
| 量化解释 | 降低参数数值精度以减少资源需求 | 人工检查：主旨基本合理，未满足两句话要求 |
| KV解释 | “快速存储和检索模型参数” | 人工检查：缓存对象描述错误 |
| 短上下文提取 | “设备B的工作模式是20W模式。” | 内容相关，但不符合只输出目标值的格式 |
| 长上下文提取 | `BX-02` | 通过 |

HTTP调用成功 **10/10**，10条正式请求均明确记录缓存为0；8条自动要求通过 **5/8**，其余2条单独人工检查。输出均正常停止。

这里既有事实选择错误的可能，也有“内容包含目标、格式却不合要求”的情况。严格输出契约下，添加解释仍然是失败；评估时应把失败原因写清楚。单条457-token上下文提取成功，也不足以宣称模型已具备稳定的长文本理解能力。

### 5.4 三档PPL：Q8接近FP16，Q4在本语料上更高

| 模型 | PPL | 工具报告的±项 | 相对FP16变化 |
| --- | ---: | ---: | ---: |
| FP16 | 13.4817 | 1.56765 | — |
| Q8_0 | 13.5357 | 1.57742 | +0.40% |
| Q4_K_M | 14.7094 | 1.74695 | +9.11% |

![三档量化PPL](../results/jetson_day56_20261204/quantization_ppl.png)

本次同一文本下，Q8_0的PPL点估计接近FP16，Q4_K_M更高。结合前面已经测得的文件大小与推理速度，可以说明压缩存在质量代价，不能只看模型变小与Decode加速。

不过，这里仅有2个chunk。`llama-perplexity` 的 `±` 是工具报告的估计不确定度，**不是重复5次的标准差，也不是两个模型差值的置信区间**。不能依据误差条重叠直接判定“量化没有影响”，也不能把9.11%解释为总体质量损失。Q8结果接近也不意味着无损量化。

### 5.5 日志提取：信息命中与原始JSON合规不同

三档使用同一设备日志，请求提取设备ID、告警级别与故障原因。原始输出如下：

| 模型 | 外层格式 | 对象中的字段 | 值的人工检查 | 完整回答为严格JSON对象 |
| --- | --- | --- | --- | --- |
| FP16 | Markdown代码围栏 | 设备ID、告警级别、故障原因 | 与日志信息一致 | 否 |
| Q8_0 | Markdown代码围栏 | 设备ID、告警级别、故障原因 | 与日志信息一致 | 否 |
| Q4_K_M | Markdown代码围栏 | device_id、alarm_level、fault_reason | 与日志信息一致 | 否 |

三档接口均成功、正常停止，但严格JSON均失败。由于解析没有通过，原自动统计中的字段匹配值为 `None`，表示未判定。表中字段和值来自对原始回答的**人工观察**，不是修改自动规则后新增的通过项。

Q4使用了英文键名，与预设的中文键名对象不同；然而提示词没有通过明确schema锁定键名，因此这一个例子不足以证明“Q4导致schema保持能力下降”。三个模型共同添加代码围栏，说明仅靠自然语言提示尚未在本例保证原始格式合规。

## 六、踩坑记录

### 6.1 HF参照连续输出“!”：先验证参照本身

最初HF FP16 eager参照在所有题目中连续输出“!”。不能把这个无效参照拿来判定ORT导出错误。诊断首先检查权重加载和logits：

| 诊断配置 | 非有限权重张量 | 末位置logits | 首token |
| --- | ---: | --- | --- |
| FP16 + eager | 0 | 151936个全部为NaN | ID 0，即`!` |
| FP16 + SDPA | 0 | 全部有限 | ID 17，即`2` |
| BF16 + eager | 0 | 全部有限 | ID 17，即`2` |

三组都没有缺失或额外权重键。FP16 eager的直接前向与generate首步都出现NaN；因此不能仅怀疑后续KV循环。ID 0解码为`!`，这解释了错误选词如何表现成连续感叹号，但不代表选择结果有语义。

当前证据把问题缩小到这套软件环境中的**FP16 eager数值执行路径**；尚未定位第一个产生非有限值的具体算子，不能声称已证明是某层QK乘法溢出。切换SDPA后，需要完成8题正式对照，不能只凭“1+1回答2”就宣布闭环。

中间有结果目录虽然包含`sdpa`，日志仍显示`eager`，仍属于无效参照。最终通过实际加载参数、运行时检查与逐步logits检查，才得到8/8一致结果。`Sliding Window Attention ... not implemented`提示在正常与异常路径都出现，也不能单凭该提示锁定根因。

### 6.2 日志中的0 MiB不是最终KV分配

容量服务启动日志先出现了`CUDA0 KV buffer size = 0.00 MiB`，后面才出现对应容量的14、56或112 MiB。只取第一条会误判为没有KV；把不同初始化阶段的记录相加也不是可靠方法。本次保留全部证据，按设备取最终分配记录，并用`/slots`实际容量及理论值交叉核对。

### 6.3 格式后处理不能冒充原始合规

此前日志提取分析若先删除Markdown围栏再解析，只能说明“后处理后能解析”，不能说明模型原始输出就是JSON。本轮保留原文、直接解析，三档均为严格JSON失败；后续若采用约束解码，应单独作为改变条件后的实验。

PPL比较应保持相同参数、语料和统计口径，不拼接条件不完整的摘要。JSON应保留原始回答，避免把围栏剥离后的对象误记为原文合规；这些结果均不足以给出“格式全部通过”或“量化无损”的结论。

## 七、实验结论与适用边界

容量预算应同时考虑**配置的KV预分配、模型权重和执行开销**。本次相同短请求已经证明，容量增大时实际KV分配会同步增加；不能只按当前请求几十个token估算服务内存。

ORT FP16链路已完成执行、固定用例和源模型参照三个层次的验证，ALL图优化在所测8题中没有改变生成token。但模型原有的知识错误和指令格式问题仍然存在；一致性验收不能替代任务验收。

Q4 HTTP服务可完成本轮全部调用并保持缓存关闭，适合作为已验证的端侧服务实现。当前结果不支持将其宣称为可靠的结构化输出组件，也不支持用5/8与ORT的3/6比较精度优劣。PPL则提供了小语料下的量化代价线索，结论应限定于此次文本与评估设置。

## 八、数据与代码

> - KV与HTTP检查代码：[jetson_day6_capacity_quality.py](../scripts/jetson_day6_capacity_quality.py)；容量表：[kv_capacity.csv](../results/jetson_day56_20261204/kv_capacity.csv)；10条HTTP结果：[http_functional.csv](../results/jetson_day56_20261204/http_functional.csv)。
> - ORT固定用例代码：[jetson_day5_ort_validate.py](../scripts/jetson_day5_ort_validate.py)；源模型代码：[jetson_day5_hf_reference.py](../scripts/jetson_day5_hf_reference.py)；源模型输入用例：[jetson_day5_validate_cases.json](../results/jetson_day56_20261204/raw/server3090/jetson_day5_validate_cases.json)；一致性表：[source_equivalence.csv](../results/jetson_day56_20261204/source_equivalence.csv)。
> - HF诊断代码：[jetson_day5_hf_diagnose.py](../scripts/jetson_day5_hf_diagnose.py)；诊断结果：[hf_diagnostics.csv](../results/jetson_day56_20261204/hf_diagnostics.csv)；有效源模型原始对照：[comparison.json](../results/jetson_day56_20261204/raw/server3090/results/jetson_day5_hf_reference_sdpa_20261204_042139/comparison.json)。
> - PPL表：[ppl.csv](../results/jetson_day56_20261204/ppl.csv)；评估文本：[eval_text.txt](../results/jetson_day56_20261204/raw/server3090/results/quant_quality_ppl_20261204_045759/eval_text.txt)；FP16原始日志：[ppl_f16.log](../results/jetson_day56_20261204/raw/server3090/results/quant_quality_ppl_20261204_045759/ppl_f16.log)。
> - 原始JSON检查代码：[quant_quality_json_raw.py](../scripts/quant_quality_json_raw.py)；三档结果：[json_extraction.csv](../results/jetson_day56_20261204/json_extraction.csv)；统计与绘图代码：[jetson_day56_analyze.py](../scripts/jetson_day56_analyze.py)。

参考：[llama.cpp perplexity](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md)、[Transformers 4.51.3 Qwen2实现](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/modeling_qwen2.py)、[Linux内存统计](https://docs.kernel.org/filesystems/proc.html)。
