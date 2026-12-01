# Jetson Day 2 文件包

本包对应 2026-12-01 的 Q4_K_M 实验，保留原始上传归档与原样解包文件。将下面三个目录合并到项目同名目录，链接即可按相对路径跳转。

| 位置 | 内容 |
|---|---|
| `notes/Jetson_Day2.md` | 实验目的、控制条件、结果与分析、操作及复现指令 |
| `scripts/jetson_day2_analyze.py` | 从原始包重建 CSV、统计和四张图 |
| `scripts/jetson_day2_run.sh` | 在 Jetson 上执行单项任务；不自动切模式或重启 |
| `results/jetson_day2_20261201/` | 四张 PNG、八份 CSV、验证摘要、原始包及原样文件 |

在项目根目录重建分析：

```bash
python3 scripts/jetson_day2_analyze.py \
  --raw-archive results/jetson_day2_20261201/raw_results.tar.gz \
  --output results/jetson_day2_20261201 --plots
```

分析只需要 Python 标准库；绘图额外需要 matplotlib。不运行模型，不要求 CUDA。每份输入 JSON 的均值和样本标准差均从原始计时重新核验。

注意：整机 RAM 不是模型独占内存，KV 分配量不是实际填入 token 数；全窗口功率不是精确的 Decode 每 token 能耗。GPU/EMC 实际频率在本批监控中缺失，不以零值或开始前的配置快照代替。原程序 build 为 unknown，仅持续测试附有二进制哈希。

Jetson 测量脚本是整理后的复现入口，已做语法检查，未在本地重新运行设备测试。下一阶段为真实服务延迟测试，本包不包含这一阶段的结果。
