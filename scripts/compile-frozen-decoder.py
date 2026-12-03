#!/usr/bin/env python3
"""Compile the 24 frozen P4 layers used by Qwen Chat."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="original Qwen/Qwen3.5-2B checkpoint")
    parser.add_argument("inputs", type=Path, help="extracted decoder input archive")
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    root = Path(__file__).resolve().parent.parent
    compiler = root / "compiler"
    source, inputs, output = args.source.resolve(), args.inputs.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "build-logs"
    logs.mkdir(exist_ok=True)
    profile = json.loads((root / "app/model/frozen-deployment.json").read_text())
    attestation = json.loads((inputs / "attention/manifest.json").read_text())
    checksum = profile["attention_scales_sha256"]
    if attestation["checkpoint_sha256"] != checksum:
        raise ValueError("Expected attention packs matching the frozen checkpoint")
    config = json.loads((source / "config.json").read_text())["text_config"]
    layer_types = config["layer_types"]
    if len(layer_types) != 24:
        raise ValueError("Expected Qwen3.5-2B text configuration")

    def build(index):
        layer_type = layer_types[index]
        flags = [
            str(compiler / "pulsar-python"),
            str(compiler / "speed_goal/native_compile.py"), str(source), str(output),
            "--qat", str(inputs / "qat"),
            "--attention-packs", str(inputs / "attention"),
            "--layers", str(index), "--tokens", "4", "--context", "256", "--block-linear", "pad8",
        ]
        if layer_type == "linear_attention":
            flags.extend(("--lazy-gdn", "--bf16-gdn-dots", "--project-pending-gdn",
                          "--append-only-gdn", "--pending-gdn-slots", "8"))
        log = logs / f"layer-{index:02}.log"
        print(f"Building layer {index} ({layer_type})", flush=True)
        with log.open("w") as output_log:
            result = subprocess.run(flags, cwd=compiler, stdout=output_log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Layer {index} compilation failed. See {log}")
        artifact = output / f"qwen3_5_text_t4_l{index}.axmodel"
        with artifact.open("rb") as model:
            sha256 = hashlib.file_digest(model, "sha256").hexdigest()
        return {"layer": index, "class": layer_type, "file": artifact.name,
                "bytes": artifact.stat().st_size, "sha256": sha256}

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        layers = list(pool.map(build, range(len(layer_types))))
    manifest = {"checkpoint_step": profile["checkpoint_step"], "attention_scales_sha256": checksum,
                "chip": "AX620E", "context": 256, "tokens": 4, "layers": layers}
    pending = output / "manifest.json.tmp"
    pending.write_text(json.dumps(manifest, indent=2) + "\n")
    pending.replace(output / "manifest.json")


if __name__ == "__main__":
    main()
