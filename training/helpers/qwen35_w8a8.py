"""SmoothQuant-style W8A8 modules and loader for Qwen3.5-2B text decoder MLPs."""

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


def quantize_weight(weight, smooth_scale):
    """Quantize W*smooth per output channel after SmoothQuant column scaling."""
    scaled = weight.float() * smooth_scale[None, :]
    scale = scaled.abs().amax(dim=1, keepdim=True).div_(127).clamp_min_(1e-12)
    quantized = torch.round(scaled / scale).clamp_(-127, 127).to(torch.int8)
    return quantized.contiguous(), scale.squeeze(1).contiguous()


class SmoothInt8Linear(nn.Module):
    """Dynamic per-token INT8 activations times per-output-channel INT8 weights."""

    def __init__(self, in_features, out_features, device=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.int8, device=device))
        self.register_buffer("weight_scale", torch.empty(out_features, dtype=torch.float32, device=device))
        self.register_buffer("smooth_scale", torch.empty(in_features, dtype=torch.float32, device=device))

    def _fallback(self, x):
        """CPU/debug path: same INT8 values, followed by BF16 matmul."""
        xf = x.reshape(-1, self.in_features).float()
        xs = xf / self.smooth_scale
        act_scale = xs.abs().amax(dim=1, keepdim=True).div_(127).clamp_min_(1e-12)
        qx = torch.round(xs / act_scale).clamp_(-127, 127).to(torch.int8)
        xdq = qx.float() * act_scale
        wdq = (self.weight.float() * self.weight_scale[:, None]).to(x.dtype)
        return F.linear(xdq.to(x.dtype), wdq).reshape(*x.shape[:-1], self.out_features)

    def forward(self, x):
        if not x.is_cuda:
            return self._fallback(x)
        original_shape = x.shape
        xf = x.reshape(-1, self.in_features).float()
        scaled = xf / self.smooth_scale
        act_scale = scaled.abs().amax(dim=1, keepdim=True).div_(127).clamp_min_(1e-12)
        qx = torch.round(scaled / act_scale).clamp_(-127, 127).to(torch.int8)
        rows = qx.shape[0]
        # cuBLASLt INT8 on this PyTorch build requires M > 16. Padding to 32
        # keeps the numerical operation a true INT8 GEMM for single-token decode.
        padded = 32 if rows < 32 else rows
        if padded != rows:
            qx = torch.cat((qx, qx.new_zeros((padded - rows, self.in_features))), dim=0)
        acc = torch._int_mm(qx, self.weight.t())
        if padded != rows:
            acc = acc[:rows]
        out = acc.float() * act_scale * self.weight_scale[None, :]
        return out.to(x.dtype).reshape(*original_shape[:-1], self.out_features)

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                "weight=int8, activation=int8 (per-token), smoothquant=smooth_scale")


def replace_mlp_linears(model, device=None):
    for layer in model.model.layers:
        for name in MLP_PROJECTIONS:
            old = getattr(layer.mlp, name)
            setattr(layer.mlp, name, SmoothInt8Linear(
                old.in_features, old.out_features, device=device or old.weight.device
            ))


def collect_activation_max(model, batches, device):
    """Collect per-input-channel max activation for every MLP projection."""
    maxima = {}
    handles = []
    for layer_idx, layer in enumerate(model.model.layers):
        for name in MLP_PROJECTIONS:
            key = f"{layer_idx}.{name}"
            maxima[key] = torch.zeros(getattr(layer.mlp, name).in_features,
                                      dtype=torch.float32, device=device)

            def hook(module, inputs, output, key=key):
                x = inputs[0].detach()
                maxima[key].copy_(torch.maximum(
                    maxima[key], x.float().abs().amax(dim=tuple(range(x.ndim - 1)))
                ))

            handles.append(getattr(layer.mlp, name).register_forward_hook(hook))
    try:
        with torch.inference_mode():
            for input_ids in batches:
                model(input_ids=input_ids.to(device), use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return maxima


def make_smooth_scales(model, activation_max, alpha):
    """SmoothQuant s_j = max|X_j|^alpha / max|W_j|^(1-alpha)."""
    scales = {}
    for layer_idx, layer in enumerate(model.model.layers):
        for name in MLP_PROJECTIONS:
            key = f"{layer_idx}.{name}"
            weight = getattr(layer.mlp, name).weight.detach().float()
            weight_max = weight.abs().amax(dim=0).clamp_min_(1e-8)
            scale = activation_max[key].clamp_min_(1e-8).pow(alpha) / weight_max.pow(1.0 - alpha)
            scale = scale / scale.mean().clamp_min_(1e-8)
            scales[key] = scale.clamp_(1e-2, 1e2).contiguous()
    return scales


def install_w8a8_mlp(model, smooth_scales):
    """Replace MLP projections with INT8 modules initialized from current BF16 weights."""
    for layer_idx, layer in enumerate(model.model.layers):
        for name in MLP_PROJECTIONS:
            old = getattr(layer.mlp, name)
            qweight, wscale = quantize_weight(old.weight.detach(), smooth_scales[f"{layer_idx}.{name}"])
            module = SmoothInt8Linear(old.in_features, old.out_features, device=old.weight.device)
            module.weight.copy_(qweight)
            module.weight_scale.copy_(wscale)
            module.smooth_scale.copy_(smooth_scales[f"{layer_idx}.{name}"])
            setattr(layer.mlp, name, module)


def _text_state(model_dir):
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as f:
        for key in f.keys():
            yield key, f.get_tensor(key)


def load_w8a8_text_model(model_dir, device="auto"):
    import json
    model_dir = Path(model_dir)
    manifest = json.loads((model_dir / "quantization_manifest.json").read_text())
    if manifest.get("method") != "smoothquant_dynamic_w8a8":
        raise ValueError(f"Not a SmoothQuant W8A8 checkpoint: {manifest.get('method')}")
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True).get_text_config()
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)
        replace_mlp_linears(model)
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
