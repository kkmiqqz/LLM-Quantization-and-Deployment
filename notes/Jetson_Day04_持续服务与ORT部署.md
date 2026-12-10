# Jetson Day 04：持续服务稳定性与 ONNX Runtime CUDA 部署

> **平台**：Jetson Orin NX 8GB。**模型**：Qwen2.5-1.5B-Instruct。**测试**：Q4_K_M GGUF 服务压测；FP16 ONNX 跨平台部署。

## 一、实验内容与目的

本次实验在 Jetson Orin NX 上检查大语言模型的持续服务表现，并验证 ONNX 模型通过 CUDA 执行文本生成的能力。

1.  **模型服务持续运行测试**：连续约 20 分钟发送顺序请求，观察请求成功率、响应延迟与生成吞吐的变化，并结合温度、功率、内存和交换空间记录判断持续运行表现。
2.  **ONNX 模型 GPU 部署与生成验证**：建立 ONNX Runtime CUDA 运行环境，检查模型算子的实际执行后端、KV 缓存衔接，以及中文输入和回答能否正常完成。

## 二、预备知识

### 2.1 服务测试的边界
本次测试是闭环单并发（上一个请求完成，再发下一个），主要看设备在长时间运转下的稳定性（如温度、功耗、内存），而不是去测极限并发。

### 2.2 温度、功率与内存分别说明什么？
*   `VDD_IN`：模块输入功率，不等于整机插座功率。
*   `RAM`、`SWAP`：包含系统及其他进程，不能全部归于模型。
*   进程 `RSS`：服务进程的常驻内存，不是完整的 GPU 分配量。
*   `pswpin`、`pswpout`：系统换页增量，比仅看 swap 占用更有助于判断测试期间是否发生内存交换。

### 2.3 ORT 与 I/O Binding 机制
*   **ONNX Runtime (ORT)**：执行 ONNX 计算图的引擎。
*   **Execution Provider (EP)**：具体硬件后端（如 CUDA EP 负责 GPU 计算）。
*   **ORT GenAI vs 普通 ORT**：GenAI 封装好了生成循环、分词和 KV 管理；但本机 ARM64 架构下没有 GenAI 的预编译包，因此我们使用**普通 ORT**，由 Python 脚本手动组织生成循环（手写 Prefill 和 Decode）。
*   **I/O Binding**：默认情况下，数据作为 CPU 数组交给会话，导致 KV Cache 每次都要从 GPU 显存拷回 CPU，再拷回 GPU。I/O Binding 允许我们显式指定输入输出所在的显存缓冲，直接将 `present` KV 作为下一步的 `past` KV 传入，极大减少了显存与内存间的往返拷贝。
*   **配置文件**：普通 ORT 加载 `model.onnx` 时，**不会**自动读取 `genai_config.json` 里的后端配置，必须由代码显式传递。

## 三、实验设计与测量口径

### 3.1 持续服务测试
*   **运行配置**：20W 功耗，4 线程，单并发槽位（`--parallel 1`），关闭前缀复用。
*   **测试用例**：“请用两句话解释什么是模型量化”，生成上限 64 token。
*   **请求安排**：先准备 1 次，正式顺序请求至约 1200 秒。
*   **监控**：`tegrastats` 以 500ms 间隔采集温度、功率、RAM、SWAP 及系统换页计数。

### 3.2 ONNX 环境与模型接口
*   **组件**：aarch64，Python 3.10，CUDA 12.6，cuDNN 9.3，`onnxruntime-gpu==1.24.0`。
*   **模型**：FP16 ONNX，外部权重约 2952.40 MiB，28 层，KV 头为 2，图输入 58 个，输出 57 个。
*   **功能测试**：使用不包含预热的单次中文生成验证。

## 四、操作步骤与核心指令

### 4.1 启动持续服务与压测
```bash
# 1. 启动单槽位服务
./build/bin/llama-server -m qwen-q4.gguf -ngl 99 -dev CUDA0 -t 4 -c 2048 --parallel 1 --host 127.0.0.1 --port 8080

# 2. 开启资源监控（另开终端）
tegrastats --interval 500 --logfile tegrastats.log &

# 3. 执行约 20 分钟（1200s）的连续压测脚本
python3 scripts/jetson_day4_sustained.py --duration 1200
```

### 4.2 ONNX 环境准备与执行
```bash
# 1. 建独立环境，安装 ARM64 版 ORT 依赖
python3 -m venv ~/ort_env
~/ort_env/bin/pip install onnxruntime-gpu==1.24.0 tokenizers jinja2 onnx numpy

# 2. 运行手写的生成脚本（包含 I/O Binding 逻辑）
~/ort_env/bin/python scripts/jetson_day4_ort_generate.py \
  --model-dir ~/qwen-jetson/models/qwen-ort-cuda \
  --question "1+1等于几？只回答数字。" --max-new-tokens 16
```

## 五、结果与分析

### 5.1 持续服务：稳如泰山的 20 分钟
正式窗口 1201.29 秒，成功发出 599 次请求，**0 失败**。

| 指标 | 均值 ± 标准差 | 中位数 | P95 样本 |
| :--- | :--- | :--- | :--- |
| **首段正文延迟** | 122.28 ± 7.31 ms | 119.78 ms | 135.32 ms |
| **完整响应时间** | 2001.87 ± 20.64 ms | 2001.15 ms | 2036.80 ms |
| **服务端生成速度** | 15.43 ± 0.17 tok/s | 15.43 tok/s | - |

按每 5 分钟分段，末段相比首段延迟下降了 1.54%，生成吞吐上升了 0.22%。说明在当前短问题闭环条件下，**没有出现随测试推进而持续变慢的热降频或性能衰减**。

### 5.2 温度、功耗与内存
*   **温度与功耗**：GPU 温度从 57.56°C 升至 68.63°C，功率均值 11.58W，未见降频。
*   **内存**：四段系统 RAM 均值稳定在 4.5GB 左右，SWAP 全程为 0，且 `/proc/vmstat` 显示 `pswpin/pswpout` 增量为 0，未发生交换活动。进程 RSS 增加了 167.52 MiB（属于首次请求的缓存分配），后续未持续增长，未观察到内存泄漏。

### 5.3 ONNX 部署验证
经排雷修复后（详见第六节），ONNX CUDA 成功跑通：
*   **算术测试**：`1+1等于几？` -> 输出 `2`。
*   **中文解释**：`解释模型量化` -> 输出正确的中文解释（虽然只回答了一句，未满足两句要求，但验证了生成能力）。
*   **算子执行**：Profiling 记录显示，MatMul 和 GroupQueryAttention 等关键算子全在 CUDA 后端执行。

## 六、踩坑记录：诡异的“复读机”事件

在 ONNX 部署初期，程序完全没有报错，算子也确实跑在 CUDA 上，但模型却变成了**复读机**——输入什么问题，它就原样复述什么问题，然后输出 EOS。

### 6.1 从现象往回找：先排算法，再查配置

**起点是 ONNX 生成脚本无法正常回答问题**。我们按以下步骤进行了排查：

| 排查步骤 | 想区分什么 | 发生了什么 |
| :--- | :--- | :--- |
| **1. 查 KV Cache 传递** | 是不是手写生成循环，KV 缓存接错导致上下文丢失？ | 写脚本对比“复用 KV”和“完整重算”。两者每一步选出的 token 完全一致，logits 最大误差仅 0.109。说明 KV 传递逻辑是对的，**但两条路径都错了**。 |
| **2. 查聊天模板** | 是不是输入少了 `<|im_start|>assistant\n` 等关键标记？ | 打印实际送入模型的解码文本，模板完全正确，不存在漏拼。 |
| **3. 对比配置文件** | 是不是缺少了模型导出时要求的关键配置？ | 翻看 `genai_config.json`，发现导出时明确要求 `enable_skip_layer_norm_strict_mode=1`。而我们在 Python 里手写 CUDA EP 时，**没有传这个参数**！ |

### 6.2 真相大白：LayerNorm 融合算子的精度刺客
ONNX 导出时，为了极速，会把 LayerNorm 融合成专有算子（`SkipSimplifiedLayerNormalization`）。如果不开启严格模式，底层浮点精度会发生微小损失。大模型对精度极其敏感，误差累积导致内部逻辑崩塌，直接失去指令遵循能力，变成了复读机。

**解决**：在 `providers` 配置中显式加上 `"enable_skip_layer_norm_strict_mode": "1"`，模型瞬间恢复智商，准确输出了 `2` 和中文解释。

## 七、实验结论与适用边界

1.  **Q4 常驻服务在端侧完全可用**：20W 模式下，连续高负载 20 分钟，稳定提供 15.4 tok/s，无热降频、无内存泄漏。
2.  **ONNX 部署成功**：普通 ORT CUDA 完成了完整前向、KV 衔接及中文生成。
3.  **排雷经验**：“代码跑通”与“逻辑正确”是两码事。当手写推理脚本遇到不报错的“玄学”输出（如复读机）时，必须回归模型导出时的配置文件，逐项比对后端会话参数。

---
## 八、数据与代码
- 压测与生成脚本：[jetson_day4_sustained.py](../scripts/jetson_day4_sustained.py) | [jetson_day4_ort_generate.py](../scripts/jetson_day4_ort_generate.py)
- 监控与异常数据：[telemetry.csv](../results/jetson_day4_20261203/telemetry.csv) | [KV对照](../results/jetson_day4_20261203/kv_comparison.csv)
- 完整数据包：[raw_results.tar.gz](../results/jetson_day4_20261203/raw_results.tar.gz)

---
[前篇](Jetson_Day03_流式时延与前缀KV复用.md) · [总目录](README.md) · [后篇](Jetson_Day05_ORT调优与长输入资源.md)
