# Day 07：生成Q8_0、Q4_K_M并检查问答

[前篇](Day06_llama_cpp编译与GGUF转换.md) · [总目录](README.md) · [后篇](Day08_Prefill_Decode与微批次基准.md)

## 一、实验内容与目的

从同一FP16 GGUF生成Q8_0和Q4_K_M，检查文件大小、模型加载与短问答。标准化性能和质量评估分别放在Day08、Day09；本篇不凭单次回答证明量化无损。

## 二、预备知识

### 2.1 这次才真正改变权重的表示位宽

Day06得到的是FP16 GGUF：容器已经换了，但主要权重仍使用16-bit浮点表示。本篇从这同一份文件生成Q8_0与Q4_K_M，才开始把Day05的量化原理应用到完整模型。

量化文件不仅保存整数，还要保存分组尺度等恢复关系。运行时必须理解这套布局，才能按正确规则计算。因此，Q8_0和Q4_K_M是具体格式名称，不是随意给文件取的标签。

### 2.2 从一个Q8_0块理解额外开销

Q8_0按块组织数据，每块保存32个INT8整数和1个FP16尺度：

$$
32\times1\ \mathrm{B}+1\times2\ \mathrm{B}=34\ \mathrm{B}.
$$

把尺度分摊到32个权重，平均为`34×8/32=8.5 bit/权重`。所以它虽然叫Q8，也不意味着整个文件严格只用8 bit保存每个参数。

Q4_K_M是以4-bit为主、结合不同张量策略的混合量化方案。整个模型还包括较高精度张量和元数据，不能只按参数量乘0.5字节预测最终文件大小。

### 2.3 CPU量化与GPU推理是不同阶段

量化工具在离线阶段读取FP16权重，生成新的文件；推理引擎在使用阶段读取该文件，计算回答。**在CPU上生成Q4文件，不妨碍之后把该文件交给GPU推理。**

执行量化矩阵运算时，后端需要处理整数打包、尺度和相应计算路径。有的实现会把这些处理与矩阵计算融合，不一定先恢复出完整的FP16模型。因此，文件缩小能减少权重数据量，但速度还要实际测试。

## 三、实验设计

使用同一FP16 GGUF为量化输入。先生成文件，再在RTX3090上用相同短问题运行CLI。历史CLI请求只用于功能和初步速度观察，没有相同预热、重复统计与固定实际输出长度。

## 四、操作步骤与核心指令

### 4.1 先准备量化工具

在项目根目录使用已固定版本的源码构建CPU量化工具。已有该程序时可直接使用：

```bash
cd /root/rivermind-fs
cmake -S llama.cpp -B llama.cpp/build_cpu -DGGML_CUDA=OFF
cmake --build llama.cpp/build_cpu -j4 --target llama-quantize
```

`build_cpu`与Day06的CUDA构建目录分开。这里用CPU完成离线量化；后面问答仍调用CUDA构建中的`llama-cli`。

### 4.2 从同一个FP16文件生成两档权重

```bash
./llama.cpp/build_cpu/bin/llama-quantize \
  /root/rivermind-data/models/qwen-f16.gguf \
  /root/rivermind-data/models/qwen-q8.gguf Q8_0

./llama.cpp/build_cpu/bin/llama-quantize \
  /root/rivermind-data/models/qwen-f16.gguf \
  /root/rivermind-data/models/qwen-q4.gguf Q4_K_M
```

三个位置参数依次为输入文件、输出文件和量化类型。Q8与Q4都从FP16母本生成，不先量化成Q8后再把Q8量化成Q4，避免引入不同的转换链路。

### 4.3 检查短问答

```bash
./llama.cpp/build/bin/llama-cli \
  -m /root/rivermind-data/models/qwen-q4.gguf \
  -p "用一句话解释端侧推理" -n 32 -ngl 99
```

`-m`选择模型，`-p`提供提示词，`-n`给新增输出设上限，`-ngl`请求GPU层执行。另两档替换模型路径；32仍是上限，不保证每条输出长度相同。

## 五、结果与分析

| 文件格式 | 文件大小记录 | CLI Prompt / token·s⁻¹ | CLI Generation / token·s⁻¹ |
| --- | --- | ---: | ---: |
| FP16 | `ls -lh`约2.9G | 475.5 | 123.2 |
| Q8_0 | `ls -lh`约1.6G | 1716.4 | 199.6 |
| Q4_K_M | `ls -lh`约941M | 1009.3 | 185.7 |

三档能给出与端侧推理相关的中文回答，量化文件明显更小。上述体积沿用原终端的显示值。后续12月4日记录Q4完整文件为986,048,672B，即940.37MiB；bench报告的模型张量载荷为980,097,536B，即934.69MiB。两者相差约5.68MiB，包含容器元数据等，不能把张量载荷直接标成完整文件大小。比较容量时还应统一字节或MiB单位。

Q8在这次CLI观察中比Q4更快，并不能证明Q8普遍优于Q4；固定工作负载的Day08得到不同Decode排序。短输入、实际输出、初始化状态和执行参数都可能参与变化，本轮没有定位唯一原因。

CLI的Prompt计时不等于含模型加载的总耗时，因此不能说“Q8文件加载更快，所以Prompt吞吐更高”。把加载、输入计算和生成计时分开，才便于解释后续差异。

## 六、踩坑记录

当时CUDA共享库出现`file too short`，`nvidia-smi`也不可用。重启云实例后映射恢复，CPU量化工具则可绕开该CUDA依赖。系统盘曾满，但记录不足以证明磁盘满就是驱动映射异常的唯一原因；不应在容器内盲目覆盖宿主机驱动文件。

## 七、实验结论与适用边界

本篇完成真实低位宽文件的生成及问答连通。压缩大小、执行性能、输出质量是三个独立检查项，后两项需要后续固定条件实验。

## 八、数据与代码

- 原始问答与大小记录：[day07_quant_benchmark.txt](../results/day07_quant_benchmark.txt)。
- 模型文件由本地数据目录管理，不纳入代码仓库；文件名为`qwen-f16.gguf`、`qwen-q8.gguf`、`qwen-q4.gguf`。
