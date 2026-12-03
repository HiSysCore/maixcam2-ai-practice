"""Group-wise asymmetric INT4 weight-only MLP modules and loader (W4A16)."""

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5TextRotaryEmbedding,
)

try:
    from qwen35_w4a8 import pack_int4, quantize_weight_w4, unpack_int4
except ImportError:
    from w4_packing import pack_int4, quantize_weight_w4, unpack_int4

MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


class W4A16Linear(nn.Module):
    """Asymmetric per-group INT4 weights with BF16 activations and matmul."""

    def __init__(self, in_features, out_features, group_size, device=None):
        super().__init__()
        if in_features % group_size or in_features % 2:
            raise ValueError((in_features, group_size))
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("weight_packed", torch.empty((out_features, in_features // 2), dtype=torch.uint8, device=device))
        self.register_buffer("weight_scale", torch.empty((out_features, in_features // group_size), dtype=torch.float32, device=device))
        self.register_buffer("weight_zero", torch.empty((out_features, in_features // group_size), dtype=torch.uint8, device=device))
        self._weight_cache = None

    def dequantize(self, dtype=None):
        q = unpack_int4(self.weight_packed, self.in_features).float()
        groups = q.reshape(self.out_features, -1, self.group_size)
        zero = self.weight_zero.float()[..., None]
        scale = self.weight_scale[..., None]
        weight = ((groups - zero) * scale).reshape(self.out_features, self.in_features)
        return weight.to(dtype or torch.bfloat16)

    def cache_dequantized_weight(self):
        self._weight_cache = self.dequantize(torch.bfloat16).contiguous()

    def forward(self, x):
        weight = self._weight_cache if self._weight_cache is not None else self.dequantize(x.dtype)
        return F.linear(x, weight)

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"group_size={self.group_size}, weight=uint4/asymmetric, activation=bfloat16")


def replace_mlp_linears(model, group_size, device=None):
    for layer in model.model.layers:
        for name in MLP_PROJECTIONS:
            old = getattr(layer.mlp, name)
            setattr(layer.mlp, name, W4A16Linear(
                old.in_features, old.out_features, group_size, device=device or old.weight.device
            ))


def enable_weight_cache(model):
    count = 0
    for module in model.modules():
        if isinstance(module, W4A16Linear):
            module.cache_dequantized_weight()
            count += 1
    return count


def _text_state(model_dir):
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as f:
        for key in f.keys():
            yield key, f.get_tensor(key)


def load_w4a16_text_model(model_dir, device="auto"):
    import json
    model_dir = Path(model_dir)
    manifest = json.loads((model_dir / "quantization_manifest.json").read_text())
    if manifest.get("method") != "groupwise_asymmetric_w4a16":
        raise ValueError(f"Not a W4A16 checkpoint: {manifest.get('method')}")
    group_size = int(manifest["weight_group_size"])
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True).get_text_config()
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)
        replace_mlp_linears(model, group_size)
    state = dict(_text_state(model_dir))
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config)
    model.tie_weights()
    if set(missing) != {"lm_head.weight"} or unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: missing={missing}, unexpected={unexpected}")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    model = model.eval().to(device)
    model.tie_weights()
    return model
