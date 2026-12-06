"""Read the local Qwen3.5 weights on demand, including the original G16 INT4 codes."""
from pathlib import Path
import json
import struct

import ml_dtypes
import numpy as np
from axnn.yasched.llm_builder.llm_utils import Config


_DTYPES = {"BF16": ml_dtypes.bfloat16, "F32": "<f4", "F16": "<f2", "U8": "u1",
           "I32": "<i4", "I64": "<i8"}


class Checkpoint:
    def __init__(self, directory, *, int4_format=None, mtp_only=False, center_weight=False,
                 reconstruct_bf16=False, filenames=None):
        directory = Path(directory)
        index = directory / "model.safetensors.index.json"
        if filenames is not None:
            shards = [directory / filename for filename in filenames]
        elif index.exists():
            weight_map = json.loads(index.read_text())["weight_map"]
            shards = sorted({directory / name for name in weight_map.values()})
        else:
            shards = [directory / "model.safetensors"]
        self.entries = {}
        self.int4_format = int4_format
        self.center_weight = center_weight
        self.reconstruct_bf16 = reconstruct_bf16
        for path in shards:
            with path.open("rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(size))
            for stored_name, meta in header.items():
                if stored_name == "__metadata__":
                    continue
                name = stored_name
                if mtp_only:
                    if name.startswith("mtp.layers.") or name.startswith("mtp.norm."):
                        name = "model." + name.removeprefix("mtp.")
                    elif name.startswith("model.language_model.embed_tokens."):
                        name = name.replace("model.language_model.", "model.", 1)
                    elif not name.startswith("mtp."):
                        continue
                self.entries[name] = (path, size + 8 + meta["data_offsets"][0],
                                      _DTYPES[meta["dtype"]], tuple(meta["shape"]))
        self.quantized = {name.removesuffix(".weight_packed")
                          for name in self.entries if name.endswith(".weight_packed")}

    @property
    def sf_map(self):
        return {name: True for name in self.keys()}

    def keys(self):
        names = set(self.entries)
        if self.int4_format:
            for name in self.quantized:
                names.update(name + "." + suffix for suffix in ("qweight", "qzeros", "scales", "g_idx"))
        if self.reconstruct_bf16:
            names.update(name + ".weight" for name in self.quantized)
        return sorted(names)

    def has_key(self, name):
        if name in self.entries or (name == "lm_head.weight" and "model.embed_tokens.weight" in self.entries):
            return True
        module, _, suffix = name.rpartition(".")
        if module not in self.quantized:
            return False
        if self.reconstruct_bf16 and suffix == "weight":
            return True
        return self.int4_format is not None and suffix in ("qweight", "qzeros", "scales", "g_idx")

    def read(self, name):
        path, offset, dtype, shape = self.entries[name]
        return np.memmap(path, mode="r", offset=offset, dtype=dtype, shape=shape)

    def components(self, name):
        return tuple(self.read(name + "." + s) for s in ("weight_packed", "weight_scale", "weight_zero"))

    def reconstructed_weight(self, name):
        packed, scales, zeros = self.components(name)
        codes = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.uint8)
        codes[:, ::2] = packed & 15
        codes[:, 1::2] = packed >> 4
        grouped = codes.reshape(*scales.shape, -1).astype(np.float32)
        grouped -= zeros[..., None]
        grouped *= scales[..., None]
        return grouped.reshape(codes.shape).astype(ml_dtypes.bfloat16)

    def get(self, key_name, return_pt=False):
        name = "model.embed_tokens.weight" if key_name == "lm_head.weight" and key_name not in self.entries else key_name
        if name in self.entries:
            value = self.read(name)
        else:
            module, _, suffix = name.rpartition(".")
            if module not in self.quantized:
                return None
            if suffix == "weight" and self.reconstruct_bf16:
                value = self.reconstructed_weight(module)
            elif not self.int4_format:
                return None
            elif suffix == "qweight":
                packed, _, _ = self.components(module)
                value = np.ascontiguousarray(packed.view("<i4").T)
            elif suffix == "scales":
                _, scales, _ = self.components(module)
                value = np.ascontiguousarray(scales.T)
            elif suffix == "qzeros":
                _, _, zeros = self.components(module)
                offset = 1 if self.int4_format == "gptq" else 0
                nibbles = ((np.full(zeros.T.shape, 8, dtype=np.int32) if self.center_weight
                            else zeros.T.astype(np.int32)) - offset) & 15
                blocks = nibbles.reshape(nibbles.shape[0], -1, 8).astype(np.uint32)
                shifts = np.arange(8, dtype=np.uint32) * 4
                value = np.bitwise_or.reduce(blocks << shifts, axis=-1).view("<i4")
            elif suffix == "g_idx":
                packed, _, _ = self.components(module)
                value = np.arange(packed.shape[1] * 2, dtype=np.int32) // 16
            else:
                return None
        if return_pt:
            import torch
            if value.dtype == ml_dtypes.bfloat16:
                return torch.from_numpy(np.array(value.view(np.uint16))).view(torch.bfloat16)
            return torch.from_numpy(np.array(value))
        return value


def vendor_config(directory, context, *, int4_format=None, mtp_only=False):
    outer = json.loads((Path(directory) / "config.json").read_text())
    text = outer.get("text_config", outer)
    rope = text["rope_parameters"]
    types = ["full_attention"] if mtp_only else text["layer_types"]
    dims = ["num_attention_heads", "num_key_value_heads", "hidden_size", "head_dim", "intermediate_size",
            "vocab_size", "max_position_embeddings", "rms_norm_eps", "hidden_act"]
    config = Config(
        model_name="Qwen3.5-2B-MTP" if mtp_only else "Qwen3.5-2B-MLP-W4A16",
        model_type="qwen3_5_text",
        num_hidden_layers=len(types),
        layer_types=types,
        quant=bool(int4_format),
        quant_method=int4_format or "",
        quant_bits=4,
        quant_group_size=16,
        quant_sym=False,
        use_qk_norm=True,
        rope_theta=rope["rope_theta"],
        rope_partial_factor=rope["partial_rotary_factor"],
        rs_mrope_section=rope["mrope_section"],
        rs_rope_type="mrope",
        interleaved_mrope=rope.get("mrope_interleaved", True),
        max_kv_cache_len=context - 1,
        **{dim: text[dim] for dim in dims},
    )
    for name, value in text.items():
        if name.startswith("linear_") or name in ("attn_output_gate", "mamba_ssm_dtype"):
            setattr(config, name, value)
    return config
