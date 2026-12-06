"""Make a separate AWQ checkpoint with the tied embedding key vLLM expects.

Only the safetensors header key changes. Tensor payload bytes are streamed
unchanged and independently rehashed. No CUDA, torch import, or requantization.
The destination must not exist. The original directory is never modified.
"""

import argparse
import hashlib
import json
import shutil
import struct
import tempfile
from pathlib import Path

OLD_KEY = "lm_head.weight"
NEW_KEY = "model.embed_tokens.weight"
BLOCK = 8 * 1024 * 1024


def read_header(path):
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated safetensors prefix")
        size = struct.unpack("<Q", prefix)[0]
        if not 0 < size <= 100_000_000:
            raise ValueError("Unexpected safetensors header size")
        data = f.read(size)
        if len(data) != size:
            raise ValueError("Truncated safetensors header")
        return json.loads(data), 8 + size


def file_hash(path, offset=0):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(offset)
        for chunk in iter(lambda: f.read(BLOCK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    destination = args.destination.absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Destination must be a new directory")
    if source == destination.resolve() or source in destination.resolve().parents:
        raise ValueError("Destination must be outside the source directory")

    config = json.loads((source / "config.json").read_text())
    if config.get("tie_word_embeddings") is not True:
        raise ValueError("Expected tie_word_embeddings=true")
    if config.get("quantization_config", {}).get("quant_method") != "awq":
        raise ValueError("Expected an AWQ checkpoint")
    weights = list(source.glob("*.safetensors"))
    if {p.name for p in weights} != {"model.safetensors"}:
        raise ValueError("This repair supports only one model.safetensors file")
    if list(source.glob("*.index.json")):
        raise ValueError("Indexed checkpoints need a different repair")
    weight_file = source / "model.safetensors"
    header, payload_offset = read_header(weight_file)
    if OLD_KEY not in header or NEW_KEY in header:
        raise ValueError("Expected only lm_head.weight, without embed_tokens.weight")
    expected_shape = [config["vocab_size"], config["hidden_size"]]
    if header[OLD_KEY]["shape"] != expected_shape:
        raise ValueError("Tied weight shape does not match config")
    if header[OLD_KEY]["dtype"] != "F16":
        raise ValueError("Expected an unquantized FP16 tied embedding matrix")

    # data_offsets are relative to the tensor payload, so no offsets change.
    repaired = {
        NEW_KEY if key == OLD_KEY else key: value
        for key, value in header.items()
    }
    encoded = json.dumps(repaired, ensure_ascii=False, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=destination.name + ".partial_",
                                    dir=destination.parent))
    try:
        def ignore_weights(directory, names):
            return ["model.safetensors"] if Path(directory).resolve() == source else []

        shutil.copytree(source, staging, dirs_exist_ok=True, ignore=ignore_weights)
        output_file = staging / "model.safetensors"
        copied_hash = hashlib.sha256()
        payload_bytes = 0
        with weight_file.open("rb") as original, output_file.open("xb") as output:
            output.write(struct.pack("<Q", len(encoded)))
            output.write(encoded)
            original.seek(payload_offset)
            for chunk in iter(lambda: original.read(BLOCK), b""):
                output.write(chunk)
                copied_hash.update(chunk)
                payload_bytes += len(chunk)

        checked_header, new_offset = read_header(output_file)
        if checked_header != repaired:
            raise RuntimeError("Header verification failed")
        if file_hash(output_file, new_offset) != copied_hash.hexdigest():
            raise RuntimeError("Tensor payload verification failed")
        from safetensors import safe_open
        with safe_open(str(output_file), framework="numpy") as checked:
            names = set(checked.keys())
            if names != set(repaired) - {"__metadata__"}:
                raise RuntimeError("Safetensors tensor-name validation failed")
            if checked.get_slice(NEW_KEY).get_shape() != expected_shape:
                raise RuntimeError("Safetensors matrix-shape validation failed")

        report = {
            "source": str(source), "destination": str(destination),
            "change": {"old_key": OLD_KEY, "new_key": NEW_KEY},
            "tensor_count": len(names), "tensor_payload_bytes": payload_bytes,
            "tensor_payload_sha256": copied_hash.hexdigest(),
            "tensor_payload_identical": True,
            "source_file_sha256": file_hash(weight_file),
            "destination_file_sha256": file_hash(output_file),
            "source_config_sha256": file_hash(source / "config.json"),
            "destination_config_sha256": file_hash(staging / "config.json"),
            "scope": "Checkpoint-key compatibility repair; generation still needs verification",
        }
        if report["source_config_sha256"] != report["destination_config_sha256"]:
            raise RuntimeError("Configuration changed unexpectedly")
        (staging / "tied_weight_repair.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("Destination appeared during repair")
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging)
        raise
    print("已创建独立模型副本：", destination)
    print("权重名称：", OLD_KEY, "→", NEW_KEY)
    print("张量数量：", len(names))
    print("张量数据逐字节一致：True（SHA256校验通过）")
    print("原模型未修改；模型配置未修改；尚需运行生成验证。")
    print("修复记录：", destination / "tied_weight_repair.json")


if __name__ == "__main__":
    main()
