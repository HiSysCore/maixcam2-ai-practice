"""Run the frozen Qwen3.5 image tower using the selected board kernels."""

from math import erf, prod
from pathlib import Path
import subprocess

import numpy as np


def to_bf16(tensor):
    bits = np.ascontiguousarray(tensor, dtype=np.float32).view(np.uint32)
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded >> 16).astype("<u2")


def layer_norm(x, weight, bias):
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered * (weight / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-6)) + bias


def rotary_inputs(qkv, cos, sin):
    count = qkv.shape[0]
    query, key, value = qkv.reshape(count, 3, 16, 64).transpose(1, 2, 0, 3)

    def rotary(x):
        rotated = np.concatenate((-x[..., 32:], x[..., :32]), axis=-1)
        return x * cos + rotated * sin

    return rotary(query), rotary(key), value


def axial_attention(query, key, value):
    weights = (query @ key.swapaxes(-1, -2)) * 0.125
    weights -= weights.max(axis=-1, keepdims=True)
    np.exp(weights, out=weights)
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights @ value


def image_features(pixels, directory):
    import axengine

    directory = Path(directory)
    npu_attention = (directory / "attention.axmodel").is_file()
    patch = axengine.InferenceSession(str(directory / "patch.axmodel"))
    hidden, = patch.run(None, {patch.get_inputs()[0].name: pixels})
    del patch
    hidden = np.array(hidden, dtype=np.float32, copy=True)
    runner = Path(__file__).resolve().parent / "bin/qwen_vision_linear"
    if not runner.stat().st_mode & 0o111:
        runner.chmod(0o755)
    process = subprocess.Popen([str(runner), str(directory)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def run(stage, inputs, shape):
        process.stdin.write(bytes((stage,)))
        for tensor in inputs:
            process.stdin.write(to_bf16(tensor).tobytes())
        process.stdin.flush()
        size = 2 * prod(shape)
        data = process.stdout.read(size)
        if len(data) != size:
            raise RuntimeError("视觉 NPU 运行中断。")
        bits = np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16
        return bits.view(np.float32).reshape(shape)

    def linear(stage, x, bias):
        return run(stage, (x,), (x.shape[0], bias.size)) + bias

    try:
        with np.load(directory / "parameters.npz") as saved:
            p = dict(saved)
        for i in range(24):
            x = layer_norm(hidden, p["norm1_weight"][i], p["norm1_bias"][i])
            qkv = linear(0, x, p["qkv_bias"][i])
            query, key, value = rotary_inputs(qkv, p["cos"], p["sin"])
            if npu_attention:
                attended = run(6, (query * 0.125, key, value), query.shape)
            else:
                attended = axial_attention(query, key, value)
            attended = attended.transpose(1, 0, 2).reshape(qkv.shape[0], 1024)
            hidden += linear(1, attended, p["proj_bias"][i])
            x = layer_norm(hidden, p["norm2_weight"][i], p["norm2_bias"][i])
            x = linear(2, x, p["fc1_bias"][i])
            gelu = 0.5 * x * (1 + np.tanh(0.7978845608 * x * (1 + 0.044715 * x**2)))
            hidden += linear(3, gelu, p["fc2_bias"][i])
        x = layer_norm(hidden, p["merge_weight"], p["merge_bias"]).reshape(-1, 4096)
        x = linear(4, x, p["merge_fc1_bias"])
        scaled = (x * 0.7071067812).ravel()
        gate = np.fromiter(map(erf, scaled), dtype=np.float32, count=x.size).reshape(x.shape)
        features = linear(5, 0.5 * x * (1 + gate), p["merge_fc2_bias"])
        process.stdin.close()
        if process.wait(timeout=5):
            raise RuntimeError("视觉投影进程异常退出。")
        return features
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdin.close()
        process.stdout.close()
