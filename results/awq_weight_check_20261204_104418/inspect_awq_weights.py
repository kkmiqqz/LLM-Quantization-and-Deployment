"""Read-only CPU scan of HF and AWQ safetensors floating-point tensors.

Does not import vLLM, load a CUDA model, install packages or alter weights.
Finite tensors do not prove correct quantization or valid runtime logits.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def files_for_model(root):
    index = root / "model.safetensors.index.json"
    if index.exists():
        data = json.loads(index.read_text(encoding="utf-8"))
        files = [root / name for name in sorted(set(data["weight_map"].values()))]
    else:
        files = sorted(root.glob("*.safetensors"))
    if not files or any(not p.is_file() for p in files):
        raise FileNotFoundError(f"Missing safetensors weights or shards: {root}")
    return files


def inspect(label, root, output, torch, safe_open):
    root = root.resolve()
    files = files_for_model(root)
    rows, counts = [], Counter()
    config = root / "config.json"
    print(f"\n=== {label}: {root} ===", flush=True)
    for path in files:
        print(f"读取：{path.name} ({path.stat().st_size / 1024**2:.2f} MiB)", flush=True)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for name in f.keys():
                tensor = f.get_tensor(name)
                floating = tensor.is_floating_point()
                row = {"file": path.name, "tensor": name, "dtype": str(tensor.dtype),
                       "shape": list(tensor.shape), "elements": tensor.numel(),
                       "floating": floating, "is_scale": name.endswith(".scales") or name.endswith(".scale")}
                counts[str(tensor.dtype)] += 1
                if floating:
                    row["nan"] = int(torch.isnan(tensor).sum().item())
                    row["inf"] = int(torch.isinf(tensor).sum().item())
                    if row["is_scale"]:
                        row["zero_scale_elements"] = int((tensor == 0).sum().item())
                        row["negative_scale_elements"] = int((tensor < 0).sum().item())
                    if row["nan"] or row["inf"]:
                        print(f"NONFINITE | {name} | NaN={row['nan']} Inf={row['inf']}", flush=True)
                rows.append(row)
                del tensor
                if len(rows) % 100 == 0:
                    print(f"已检查{len(rows)}个张量", flush=True)
    floats = [r for r in rows if r["floating"]]
    bad = [r for r in floats if r["nan"] or r["inf"]]
    scales = [r for r in floats if r["is_scale"]]
    summary = {"model_dir": str(root), "files": [{"name": p.name, "bytes": p.stat().st_size} for p in files],
               "model_config": json.loads(config.read_text()) if config.exists() else None,
               "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest() if config.exists() else None,
               "tensor_count": len(rows), "dtype_counts": dict(counts),
               "floating_tensor_count": len(floats), "nonfinite_tensor_count": len(bad),
               "nan_elements": sum(r["nan"] for r in floats),
               "inf_elements": sum(r["inf"] for r in floats),
               "scale_tensor_count": len(scales),
               "scale_tensors_with_nonfinite_values": sum(bool(r["nan"] or r["inf"]) for r in scales),
               "bad_tensor_names": [r["tensor"] for r in bad],
               "all_floating_values_finite": not bad,
               "scope": "Stored floating-point tensor scan only; packed integer representation and runtime correctness are not validated."}
    save(output / f"{label}_tensors.json", rows)
    save(output / f"{label}_summary.json", summary)
    print(f"{label}汇总：张量{len(rows)}，浮点张量{len(floats)}，含NaN/Inf张量{len(bad)}，其中异常尺度张量{summary['scale_tensors_with_nonfinite_values']}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dir", type=Path, default=Path("/root/rivermind-data/models/qwen-hf"))
    parser.add_argument("--awq-dir", type=Path, default=Path("/root/rivermind-data/models/qwen-awq"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    args.output.mkdir(parents=True)
    import torch
    import safetensors
    from safetensors import safe_open
    torch.set_num_threads(4)
    save(args.output / "environment.json", {"python": sys.version, "executable": sys.executable,
         "torch": torch.__version__, "safetensors": safetensors.__version__, "architecture": platform.machine(),
         "device": "cpu", "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    summaries = {}
    for label, root in (("hf", args.hf_dir), ("awq", args.awq_dir)):
        summaries[label] = inspect(label, root, args.output, torch, safe_open)
    save(args.output / "comparison.json", summaries)
    print("\n结果目录：", args.output, flush=True)


if __name__ == "__main__":
    main()
