"""Group-wise asymmetric INT4 weights with dynamic per-token INT8 activations."""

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

MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def pack_int4(q):
    """Pack two consecutive uint4 values into one uint8, low nibble first."""
    if q.shape[-1] % 2:
        raise ValueError("INT4 packing requires an even input dimension")
    return (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8).contiguous()


def unpack_int4(packed, in_features):
    if packed.shape[-1] * 2 != in_features:
        raise ValueError((packed.shape, in_features))
    q = torch.empty((packed.shape[0], in_features), dtype=torch.uint8, device=packed.device)
    q[:, 0::2] = packed & 0x0F
    q[:, 1::2] = (packed >> 4) & 0x0F
    return q


def quantize_weight_w4(weight, smooth_scale, group_size, symmetric=False):
    """SmoothQuant scaling then asymmetric/symmetric per-group INT4 quantization."""
    scaled = weight.float() * smooth_scale[None, :]
    out_features, in_features = scaled.shape
    if in_features % group_size:
        raise ValueError(f"{in_features} is not divisible by group size {group_size}")
    groups = scaled.reshape(out_features, in_features // group_size, group_size)
    if symmetric:
        scale = groups.abs().amax(dim=-1).div_(7).clamp_min_(1e-8)
        zero = torch.full_like(scale, 8)
        q = torch.round(groups / scale[..., None]).clamp_(-7, 7) + 8
    else:
        minimum = groups.amin(dim=-1)
        maximum = groups.amax(dim=-1)
        scale = (maximum - minimum).div_(15).clamp_min_(1e-8)
        zero = torch.round(-minimum / scale).clamp_(0, 15)
        q = torch.round(groups / scale[..., None]) + zero[..., None]
    q = q.clamp_(0, 15).to(torch.uint8).reshape(out_features, in_features)
    return pack_int4(q), scale.contiguous(), zero.to(torch.uint8).contiguous(), q


class W4A8Linear(nn.Module):
    """INT4 packed weights, SmoothQuant scales, and per-token INT8 activations."""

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
        self.register_buffer("smooth_scale", torch.empty(in_features, dtype=torch.float32, device=device))
        self._weight_cache = None

    def dequantize(self, dtype=None):
        q = unpack_int4(self.weight_packed, self.in_features).float()
        groups = q.reshape(self.out_features, -1, self.group_size)
        zero = self.weight_zero.float()[..., None]
        scale = self.weight_scale[..., None]
        scaled = (groups - zero) * scale
        weight = scaled.reshape(self.out_features, self.in_features) / self.smooth_scale[None, :]
        return weight.to(dtype or torch.bfloat16)

    def cache_dequantized_weight(self):
        self._weight_cache = self.dequantize(torch.bfloat16).contiguous()

    def forward(self, x):
        original_shape = x.shape
        xf = x.reshape(-1, self.in_features).float()
        scaled_x = xf / self.smooth_scale
        act_scale = scaled_x.abs().amax(dim=1, keepdim=True).div_(127).clamp_min_(1e-12)
        qx = torch.round(scaled_x / act_scale).clamp_(-127, 127).to(torch.int8)
        xdq = (qx.float() * act_scale).to(x.dtype)
        weight = self._weight_cache if self._weight_cache is not None else self.dequantize(x.dtype)
        return F.linear(xdq, weight).reshape(*original_shape[:-1], self.out_features)

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"group_size={self.group_size}, weight=uint4/asymmetric, activation=int8/per-token")


def replace_mlp_linears(model, group_size, device=None):
    for layer in model.model.layers:
        for name in MLP_PROJECTIONS:
            old = getattr(layer.mlp, name)
            setattr(layer.mlp, name, W4A8Linear(
                old.in_features, old.out_features, group_size, device=device or old.weight.device
            ))


def install_w4a8_mlp(model, smooth_scales, group_size, symmetric=False):
    for layer_idx, layer in enumerate(model.model.layers):
        for name in MLP_PROJECTIONS:
            old = getattr(layer.mlp, name)
            smooth = smooth_scales[f"{layer_idx}.{name}"]
            packed, scale, zero, _ = quantize_weight_w4(
                old.weight.detach(), smooth, group_size, symmetric=symmetric
            )
            module = W4A8Linear(old.in_features, old.out_features, group_size, device=old.weight.device)
            module.weight_packed.copy_(packed)
            module.weight_scale.copy_(scale)
            module.weight_zero.copy_(zero)
            module.smooth_scale.copy_(smooth)
            module.cache_dequantized_weight()
            setattr(layer.mlp, name, module)


def enable_weight_cache(model):
    count = 0
    for module in model.modules():
        if isinstance(module, W4A8Linear):
            module.cache_dequantized_weight()
            count += 1
    return count


def _text_state(model_dir):
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as f:
        for key in f.keys():
            yield key, f.get_tensor(key)


def load_w4a8_text_model(model_dir, device="auto"):
    import json
    model_dir = Path(model_dir)
    manifest = json.loads((model_dir / "quantization_manifest.json").read_text())
    if manifest.get("method") != "smoothquant_dynamic_w4a8":
        raise ValueError(f"Not a W4A8 checkpoint: {manifest.get('method')}")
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
