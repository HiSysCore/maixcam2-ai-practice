#!/usr/bin/env python3
"""Quantize Qwen3.5-2B decoder post-attention MLP weights to group-wise INT4 (W4A16)."""

import argparse
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from qwen35_w4a8 import quantize_weight_w4, unpack_int4

SOURCE = Path(__file__).resolve().parent.parent / "models" / "Qwen3.5-2B"
OUTPUT = Path(__file__).resolve().parent.parent / "models" / "Qwen3.5-2B-MLP-W4A16"
TEXT_PREFIX = "model.language_model."
MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
SUPPORT_FILES = (
    "LICENSE", "chat_template.jinja", "merges.txt", "tokenizer.json",
    "tokenizer_config.json", "vocab.json",
)


def is_quantized_mlp(key):
    if not key.startswith(TEXT_PREFIX + "layers.") or not key.endswith(".weight"):
        return False
    parts = key.removeprefix(TEXT_PREFIX).split(".")
    return len(parts) >= 5 and parts[0] == "layers" and parts[2] == "mlp" and parts[3] in MLP_PROJECTIONS


def reconstruct(packed, scale, zero, in_features, group_size):
    q = unpack_int4(packed, in_features).float()
    groups = q.reshape(packed.shape[0], -1, group_size)
    return ((groups - zero.float()[..., None]) * scale[..., None]).reshape(packed.shape[0], in_features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if args.group_size < 2 or args.group_size % 2:
        parser.error("--group-size must be an even integer >= 2")
    if not (source / "model.safetensors.index.json").is_file():
        parser.error(f"No sharded checkpoint index in {source}")
    if output.exists() and not args.overwrite:
        parser.error(f"Output already exists: {output} (use --overwrite to replace it)")
    if output.exists():
        shutil.rmtree(output)
    staging = output.with_name(output.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    started = time.perf_counter()
    index = json.loads((source / "model.safetensors.index.json").read_text())
    by_shard = defaultdict(list)
    for key, shard in index["weight_map"].items():
        by_shard[shard].append(key)
    state = {}
    quantized = []
    sq_error = sq_norm = 0.0
    quantized_parameters = 0
    for shard, keys in by_shard.items():
        with safe_open(source / shard, framework="pt", device="cpu") as f:
            for key in keys:
                if not key.startswith(TEXT_PREFIX):
                    continue
                target = "model." + key.removeprefix(TEXT_PREFIX)
                tensor = f.get_tensor(key)
                if not is_quantized_mlp(key):
                    state[target] = tensor
                    continue
                in_features = tensor.shape[1]
                packed, scale, zero, _ = quantize_weight_w4(
                    tensor, torch.ones(in_features), args.group_size, symmetric=False
                )
                reconstructed = reconstruct(packed, scale, zero, in_features, args.group_size)
                error = (reconstructed - tensor.float()).double()
                sq_error += error.square().sum().item()
                sq_norm += tensor.float().double().square().sum().item()
                stem = target.removesuffix(".weight")
                state[stem + ".weight_packed"] = packed
                state[stem + ".weight_scale"] = scale
                state[stem + ".weight_zero"] = zero
                quantized.append(target)
                quantized_parameters += tensor.numel()
        print(f"Read {shard} ({len(state)} tensors so far)", flush=True)

    text_config = json.loads((source / "config.json").read_text())["text_config"]
    text_config["architectures"] = ["Qwen3_5ForCausalLM"]
    text_config["dtype"] = "bfloat16"
    text_config["torch_dtype"] = "bfloat16"
    (staging / "config.json").write_text(json.dumps(text_config, indent=2, ensure_ascii=False) + "\n")
    for name in SUPPORT_FILES:
        if (source / name).is_file():
            shutil.copy2(source / name, staging / name)
    shutil.copy2(Path(__file__).with_name("qwen35_w4a16.py"), staging / "quantization_loader.py")
    # The bundled loader imports the shared packing helpers from the repo file.
    shutil.copy2(Path(__file__).with_name("qwen35_w4a8.py"), staging / "w4_packing.py")

    weight_path = staging / "model.safetensors"
    save_file(state, weight_path, metadata={
        "format": "pt",
        "quantization": "groupwise_asymmetric_w4a16",
        "group_size": str(args.group_size),
    })
    if len(quantized) != 72:
        raise RuntimeError(f"Expected 72 quantized target MLP matrices, got {len(quantized)}")
    relative_l2 = (sq_error / sq_norm) ** 0.5
    manifest = {
        "format_version": 1,
        "method": "groupwise_asymmetric_w4a16",
        "precision": "W4A16",
        "scope": "text decoder layers: all 24 post-attention MLPs",
        "activation_dtype": "bfloat16",
        "weight_dtype": "uint4",
        "weight_quantization": "asymmetric per-group min/max",
        "weight_group_size": args.group_size,
        "weight_range": [0, 15],
        "packing": "two uint4 values per uint8, low nibble first",
        "matrix_count": len(quantized),
        "quantized_parameters": quantized_parameters,
        "quantized_tensors": quantized,
        "weight_reconstruction_relative_l2": relative_l2,
        "source_model": str(source),
        "output_safetensors_bytes": weight_path.stat().st_size,
        "created_unix": int(time.time()),
    }
    (staging / "quantization_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (staging / "README_QUANTIZATION.md").write_text(
        "# Qwen3.5-2B MLP W4A16\n\n"
        "Text-only checkpoint. All 24 text-decoder post-attention MLPs (72 matrices) "
        "use asymmetric per-group INT4 weight quantization with BF16 activations. "
        f"Group size={args.group_size}; weights packed two per uint8. "
        "All non-MLP weights remain BF16; vision and MTP weights are not included.\n\n"
        "Load with `quantization_loader.load_w4a16_text_model(path)`.\n"
    )
    staging.rename(output)
    print(f"Saved {output}")
    print(f"Quantized matrices: {len(quantized)}")
    print(f"Weight relative L2 error: {relative_l2:.8f}")
    print(f"Model file: {manifest['output_safetensors_bytes'] / 2**30:.3f} GiB")
    print(f"Elapsed: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
