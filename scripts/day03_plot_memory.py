"""Plot archived Day03 measurements with accurate units and metric labels."""
from pathlib import Path
import csv
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out = root / "results/day03_kv"
out.mkdir(parents=True, exist_ok=True)
log = (root / "results/day03_kv_memory.txt").read_text(encoding="utf-8")
after = {int(n): float(v) for n, v in re.findall(r"序列长度\s+(\d+)\s*\| 纯 KV Cache 占用:\s*([\d.]+)", log)}
peaks = {int(n): float(v) for n, v in re.findall(r"序列长度\s+(\d+)\s*\| 缓存占用:.*?前向峰值:\s*([\d.]+)", log)}
lengths = sorted(after)
if lengths != [128, 512, 1024, 2048] or set(peaks) != set(after):
    raise ValueError("Unexpected archived measurements")
rows = [{"input_tokens": n, "theoretical_kv_mib": n * 28 / 1024,
         "allocated_delta_after_deleting_outputs_mib": after[n],
         "forward_peak_delta_mib": peaks[n],
         "extra_delta_above_theory_mib": after[n] - n * 28 / 1024} for n in lengths]
with (out / "kv_memory_measurements.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), dpi=160)
axes[0].plot(lengths, [r["theoretical_kv_mib"] for r in rows], "o--", label="Theoretical KV payload", color="#299a86")
axes[0].plot(lengths, [after[n] for n in lengths], "s-", label="Allocated delta, KV retained", color="#5b7e99")
axes[0].set_title("KV payload vs allocated delta")
axes[0].set_ylabel("Memory (MiB)")
axes[0].legend(fontsize=8)
axes[1].plot(lengths, [peaks[n] for n in lengths], "o-", color="#cc874d")
axes[1].set_title("Forward peak above loaded baseline")
axes[1].set_ylabel("Peak allocated delta (MiB)")
for ax in axes:
    ax.set_xlabel("Input tokens"); ax.set_xticks(lengths); ax.grid(alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Qwen2.5-1.5B FP16: archived Day03 observations")
fig.tight_layout()
fig.savefig(out / "kv_memory_measurements.png", bbox_inches="tight")
plt.close(fig)
print(out / "kv_memory_measurements.png")
