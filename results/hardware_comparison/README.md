# RTX 3090 与 Jetson 共同基线

2026-11-30，固定源码、三档模型与工作负载进行跨平台验证。完整部署过程和解释见 [Jetson Day 1 笔记](../../notes/Jetson_Day01_部署验收与共同基线.md)。

| 内容 | 路径 |
|---|---|
| Jetson 原始文件 | [jetson_orin_nx8gb/common_15w_20261130_134136](jetson_orin_nx8gb/common_15w_20261130_134136/) |
| RTX 3090 原始文件 | [rtx3090/run_20261130_055157](rtx3090/run_20261130_055157/) |
| 均值、样本标准差和配置核验 | [summary/benchmark_summary.csv](summary/benchmark_summary.csv)、[summary/validation.json](summary/validation.json) |
| 每次重复的原始性能 | [summary/repetition_samples.csv](summary/repetition_samples.csv) |
| Jetson 监控 | [逐样本 CSV](summary/jetson_telemetry_samples.csv)、[整窗汇总](summary/jetson_telemetry_summary.csv) |
| 量化相对收益 | [summary/quantization_gains.csv](summary/quantization_gains.csv) |
| 复用采集 / 分析 | [bench_common.sh](../../scripts/jetson/bench_common.sh)、[analyze_common.py](../../scripts/jetson/analyze_common.py) |

共同条件：threads=4，batch=512，microbatch=128，KV=FP16，Flash Attention 关闭，GPU 请求 99 层、实际 29/29，PP128/PP512/TG64 各 5 次。保留默认预热和全部正式样本；PP 与 TG 独立，历史深度为 0。

| 平台 | 模型 | PP128 / t/s | PP512 / t/s | TG64 / t/s |
|---|---|---:|---:|---:|
| Jetson 15W | FP16 | 674.06 | 772.54 | 6.26 |
| Jetson 15W | Q8_0 | 553.11 | 582.16 | 10.55 |
| Jetson 15W | Q4_K_M | 517.49 | 524.99 | 12.90 |
| RTX 3090 | FP16 | 12268.33 | 12283.71 | 211.64 |
| RTX 3090 | Q8_0 | 9824.69 | 10535.25 | 322.60 |
| RTX 3090 | Q4_K_M | 8980.99 | 9698.34 | 391.93 |

上表为均值；标准差与全部重复见 CSV。原始 JSON、完整加载日志和环境记录保留原内容，`validation.json` 记录归档文件 SHA256。原始模型文件 SHA256 未包含在这两份结果包中，不以相同文件名或张量大小代替字节校验证据。

![共同配置吞吐](summary/throughput_comparison.png)

本轮 Prefill 为 FP16 最快，Decode 为 Q4 最快。Q4 TG64 相对 FP16：Jetson 2.06x，3090 1.85x。这是当前配置的测量，不等于最优硬件性能或其他框架的性能。

## 测量边界

- `mean ± SD` 是同一基准进程内的五次重复，不是五次独立冷启动或置信区间。
- Jetson 监控为整窗、整机记录；包含加载、预热、PP/TG 和退出。功率使用 `VDD_IN` 当前读数，不能推导纯 Decode J/token。
- 测试前已有 swap，三档初始温度不同。短曲线不能替代后续稳定性实验。
- 保留首轮偏慢样本；观察到差异不等于定位了调频、编译或内核瓶颈。
- Jetson JSON 的 build commit 为 unknown，源码版本通过同目录 `environment.txt` 保留。两端原始日期分别使用 +08:00、+00:00，目录名称不能直接用于计算跨设备时间差。
- 尚未包含 Q4 纯 CPU、KV 深度、HTTP 服务、长期稳定性或 Jetson ORT 结果。

从仓库根目录重建：

```bash
python3 scripts/jetson/analyze_common.py \
  --jetson-dir results/hardware_comparison/jetson_orin_nx8gb/common_15w_20261130_134136 \
  --rtx3090-dir results/hardware_comparison/rtx3090/run_20261130_055157 \
  --output results/hardware_comparison/summary --plots
```

CSV 生成只依赖 Python 3.10 标准库；绘图另需 matplotlib。图表为英文标注，中文解释见笔记。
