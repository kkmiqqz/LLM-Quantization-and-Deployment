# Day 13：ONNX导出、外部权重与模型接口

[前篇](Day12_vLLM内核与生成稳定性.md) · [总目录](README.md) · [后篇](Day14_ORT_GenAI生成与计时.md)

## 一、实验内容与目的

将本地HF模型导出为FP16 CUDA目标的ONNX，理解计算图、外部权重、KV输入输出与Execution Provider。导出成功是部署起点，不等于GPU已执行完整生成。

## 二、预备知识

### 2.1 从“Python模型对象”到“计算图”

前面使用HF、llama.cpp与vLLM执行模型。本篇引入ONNX路线，是为了把模型的计算步骤保存成另一种明确的表示，再由相应运行时执行。

**计算图**记录数据经过哪些运算、每一步的输入输出及连接关系。例如$Y=XW$可以表示为一个MatMul（矩阵乘）节点：输入为X和权重W，输出为Y。这样的基本运算称为**算子（Operator）**；注意力、归一化等也可以由若干节点或专用节点表示。

**ONNX（Open Neural Network Exchange）**是保存这种图、算子和张量描述的格式。导出就是把原模型转换成相应图表示；它不是把模型运行结果提前保存好，也不自动意味着降低权重位宽。

### 2.2 图文件、外部权重和模型配置

本次模型目录把“如何计算”和“大量数值存在哪里”分开：

| 文件 | 作用 |
| --- | --- |
| `model.onnx` | 计算图、张量描述、外部数据引用 |
| `model.onnx.data` | 主要权重数值 |
| `genai_config.json` | GenAI识别模型结构、输入输出名称及生成选项的配置 |
| tokenizer、词表及模板文件 | 文本和token ID之间的转换规则 |

因此，小图文件不是压缩后的全部模型。拷贝时需要同时保留外部权重文件，并保持其引用的文件名和相对位置。

### 2.3 一张图怎样参与逐token生成

Day03已经说明，下一步需要读取历史KV。导出图用`past`表示传入的历史缓存，用`present`表示本次执行后更新的缓存：

**输入ID与past KV → 执行模型图 → logits与present KV → 选出新token → 把present作为下一步past。**

Prefill送完整输入，Decode通常每步送一个新token。图中出现动态形状，是为了让相同图描述不同历史长度，而不是必须为每个长度重新导出一张图。

这一循环解释了为什么生成模型的ONNX接口不只有“输入文本、输出答案”：它要在多次执行之间传递数值状态。

### 2.4 谁来执行ONNX：ORT、EP和GenAI

**ONNX Runtime，简称ORT，是执行计算图的运行时。Execution Provider，简称EP，是其中对接具体硬件或执行库的后端。**例如CPU EP执行相应CPU节点，CUDA EP执行支持的GPU节点。

普通ORT的会话可以执行一次图，但完整问答还需要模板、分词、循环选词、KV传递及停止判断。**ORT GenAI**在此基础上提供面向生成模型的管理接口；也可以由我们用Python手写这些步骤，后面的Jetson实验会使用后一条路线。

某个EP出现在可用列表中，表示它被构建或加载为可选后端；真正用了哪些节点，还应查看执行记录。存在CUDA EP不等于整张图所有节点都在GPU运行。

### 2.5 为什么还要核对算子版本

ONNX的IR版本描述图表示的版本，opset描述某一组算子的定义版本；不同版本可能有不同语义或输入要求。`com.microsoft`等域还包含特定实现扩展的算子，不能仅凭“.onnx”后缀保证任意引擎都支持。

**图优化**调整图的执行表达，例如融合或消除节点；**CUDA Graph**捕获和重放GPU执行流程，属于另一层机制。后续比较配置时，需要分开记录这两种“图”。

## 三、实验设计与环境记录

导出使用3090服务器已有Python3.10环境，输入`/root/rivermind-data/models/qwen-hf`，输出`qwen-ort-cuda`。

| 组件 | 历史记录 |
| --- | --- |
| onnxruntime-genai-cuda | 0.11.4 |
| onnxruntime-gpu | 1.23.2 |
| NumPy / ml_dtypes / gguf | 1.26.4 / 0.5.4 / 0.18.0 |
| Transformers | 修复时指定4.51.3，后续源模型参照也记录为4.51.3 |
| 依赖检查 | 当时终端记录`No broken requirements found.` |

本轮没有完整导出环境锁文件；旧说明中ONNX等关联版本不据此追认为已逐项核验。服务器导出环境与后面的Jetson ORT1.24.0环境是两套配置，不能合并为一个环境表。

## 四、操作步骤与核心指令

在独立的导出环境中，先检查已有组件和builder参数，避免安装时连带升级主项目依赖：

```bash
python3 -c "import onnxruntime_genai as og; print(og.__version__)"
python3 -m onnxruntime_genai.models.builder --help
```

已成功的导出入口：

```bash
python3 -m onnxruntime_genai.models.builder \
  -i /root/rivermind-data/models/qwen-hf \
  -o /root/rivermind-data/models/qwen-ort-cuda \
  -p fp16 -e cuda
```

`-i/-o`指定输入与输出目录；`-p fp16`指定表示精度；`-e cuda`指定导出执行目标，不等于已经证明所有节点实际在GPU运行。

产物检查：

```bash
ls -lh /root/rivermind-data/models/qwen-ort-cuda/
python3 -m json.tool /root/rivermind-data/models/qwen-ort-cuda/genai_config.json
```

只读取图结构，避免先把约3GB权重全部装进Python：

```python
import onnx

model = onnx.load(
    "/root/rivermind-data/models/qwen-ort-cuda/model.onnx",
    load_external_data=False,
)
print(len(model.graph.input), len(model.graph.output))
```

结构合法性检查与实际运行是不同验收。对外部数据大模型，checker可传文件路径；不能只靠文件存在判断图及权重正确。

## 五、结果与分析

builder输出了保存ONNX、GenAI配置与处理文件的完成信息。

| 文件 | 本项目大小记录 | 作用 |
| --- | --- | --- |
| model.onnx | 约167KiB；后续Jetson检查约0.16MiB | 图、张量描述与外部权重引用 |
| model.onnx.data | 后续检查2952.40MiB | FP16外部权重 |
| genai_config.json | 约1.8KiB | 模型结构、输入输出映射和运行选项 |
| tokenizer等文件 | tokenizer.json约11MiB，另有词表与模板配置 | 文本与token互转 |

后续Jetson读取同一导出模型时确认IR10、标准opset21、Microsoft域opset1，58个输入与57个输出，包含28层各自的K/V。该接口检查属于后续验证，不能写成最初导出当天已完成的步骤。

本次导出仍为FP16，主要完成表示和执行图转换；不是新的INT4压缩实验。

## 六、踩坑记录

| 问题 | 处理与经验 |
| --- | --- |
| 主包能导入，builder缺少onnx_ir | 生成工具依赖多于运行时导入；分层验证 |
| 安装新依赖触发NumPy升级，影响已有包 | 约束兼容版本并独立环境，保留修复前信息 |
| builder需要的Transformers接口缺失 | 选用与builder匹配的版本；不凭主包安装成功判断整个工具可用 |
| 下载中断或校验失败 | 文件未完整即不安装；不能用关闭校验来掩盖失败 |

`pip check`只检查声明的依赖关系，不验证CUDA库匹配、图执行或模型语义。

## 七、实验结论与适用边界

完成了FP16 CUDA目标导出，并形成图、外部权重、配置与分词器组成的可分发目录。之后依次检查加载、实际EP、KV衔接与回答；[Day14](Day14_ORT_GenAI生成与计时.md)记录服务器生成，[Jetson Day04](Jetson_Day04_持续服务与ORT部署.md)记录ARM部署和算子执行证据。

## 八、数据与代码

- 导出入口：`python -m onnxruntime_genai.models.builder`，模型目录由本地数据盘管理。
- 后续图结构记录：[qwen_graph_info.txt](../results/jetson_day4_20261203/raw/results/day4_ort/qwen_graph_info.txt)。
- 后续模型配置：[model_info.txt](../results/jetson_day4_20261203/raw/results/day4_ort/model_info.txt)。
- 官方资料：[Model Builder](https://onnxruntime.ai/docs/genai/howto/build-model.html)、[ONNX外部数据](https://onnx.ai/onnx/repo-docs/ExternalData.html)、[Execution Providers](https://onnxruntime.ai/docs/execution-providers/)。
