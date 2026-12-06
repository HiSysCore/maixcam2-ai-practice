"""Group-wise INT8 MLP modules and loader for the local Qwen3.5-2B text model."""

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


class Int8GroupwiseLinear(nn.Module):
    """Symmetric weight-only INT8 linear: INT8 weights, BF16 activations.

    Weight scales are one float32 value per contiguous input group. This keeps
    the activation path identical to BF16 and limits quantization error without
    needing calibration data.
    """

    def __init__(self, in_features, out_features, group_size, device=None):
        super().__init__()
        if in_features % group_size:
            raise ValueError(f"{in_features=} is not divisible by {group_size=}")
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer(
            "weight",
            torch.empty((out_features, in_features), dtype=torch.int8, device=device),
        )
        self.register_buffer(
            "weight_scale",
            torch.empty((out_features, in_features // group_size), dtype=torch.float32, device=device),
        )
        self._weight_cache = None

    def dequantize(self, dtype=None):
        groups = self.weight.reshape(self.out_features, -1, self.group_size)
        weight = groups.to(torch.float32) * self.weight_scale[..., None]
        return weight.reshape(self.out_features, self.in_features).to(dtype or self.weight_scale.dtype)

    def cache_dequantized_weight(self):
        """Cache the exact BF16 dequantized weight for faster acceptance studies."""
        self._weight_cache = self.dequantize(torch.bfloat16).contiguous()

    def forward(self, x):
        weight = self._weight_cache if self._weight_cache is not None else self.dequantize(x.dtype)
        return F.linear(x, weight)

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"group_size={self.group_size}, weight=int8, activation={self.weight_scale.dtype}")


def replace_mlp_linears(model, group_size):
    """Replace every decoder-layer post-attention MLP projection with INT8 storage."""
    for layer in model.model.layers:
        for name in ("gate_proj", "up_proj", "down_proj"):
            old = getattr(layer.mlp, name)
            setattr(layer.mlp, name, Int8GroupwiseLinear(
                old.in_features, old.out_features, group_size, device=old.weight.device
            ))


def _text_state(model_dir):
    """Read the text-only tensors from the quantized checkpoint."""
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as f:
        for key in f.keys():
            yield key, f.get_tensor(key)


def load_quantized_text_model(model_dir, device="auto"):
    """Load the quantized checkpoint without requiring original BF16 MLP weights."""
    model_dir = Path(model_dir)
    manifest = __import__("json").loads((model_dir / "quantization_manifest.json").read_text())
    group_size = int(manifest["group_size"])
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True).get_text_config()

    # Materialize only the checkpoint tensors. The meta construction avoids a
    # second full-size BF16 copy before loading.
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)
        replace_mlp_linears(model, group_size)
    state = dict(_text_state(model_dir))
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    # Non-persistent RoPE buffers are not in the checkpoint and must be rebuilt.
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config)
    model.tie_weights()
    allowed_missing = {"lm_head.weight"}
    if set(missing) != allowed_missing or unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: missing={missing}, unexpected={unexpected}")
    model = model.eval()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    model = model.to(device)
    model.tie_weights()
    return model


def enable_weight_cache(model):
    """Speed up W8A16 evaluation without changing its numerical result."""
    count = 0
    for module in model.modules():
        if isinstance(module, Int8GroupwiseLinear):
            module.cache_dequantized_weight()
            count += 1
    return count
