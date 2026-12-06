"""Map G16 W4 to grouped INT16/S4 convolution plus floating-point rescaling."""
import ml_dtypes
import numpy as np
from axnn.opset.tensor import Tensor

from int4_groups import GroupProjection


class ConvProjection(GroupProjection):
    def constant(self, name, data):
        self.constants[name] = data
        self.tensors[name] = Tensor(name, data.shape, data.dtype)
        return name

    def binary(self, kind, name, left, right, shape, dtype="fp32"):
        return self.emit(kind, name, {"x": left, "y": right}, shape, dtype, {"output_dtype": dtype})

    def cast(self, name, src, dtype, *, output=None):
        return self.emit("AxCast", name, {"x": src}, self.tensors[src].shape, dtype, {"to": dtype}, output=output)

    def groups(self, stem, src, count):
        key = (src, count)
        if key in self.group_inputs:
            return self.group_inputs[key]
        shape = (self.tensors[src].shape[1], count, 16)
        groups = self.reshape(f"{stem}_activation_groups", src, shape)
        groups = self.cast(f"{stem}_activation_fp32", groups, "fp32")
        absolute = self.emit("AxAbs", f"{stem}_activation_abs", {"x": groups}, shape, "fp32", {})
        peak_shape = (*shape[:2], 1)
        peak = self.emit("AxReduceMax", f"{stem}_activation_peak", {"x": absolute}, peak_shape, "fp32",
                         {"dim": [2], "keepdims": True})
        floor = self.constant(f"{stem}_activation_floor", np.array([1e-6], dtype=np.float32))
        peak = self.binary("AxMax", f"{stem}_nonzero_peak", peak, floor, peak_shape)
        divisor = self.constant(f"{stem}_step_divisor", np.array([1 / 32760], dtype=np.float32))
        scale = self.binary("AxMul", f"{stem}_activation_scale", peak, divisor, peak_shape)
        normalized = self.binary("AxDiv", f"{stem}_activation_normalized", groups, scale, shape)
        codes = self.emit("AxQuantizeLinear", f"{stem}_activation_int16", {"x": normalized}, shape, "s16",
                          {"const_inputs": {"r_scale": np.float32(1), "r_zeropoint": np.int16(0)},
                           "output_dtype": "s16"})
        code_fp = self.cast(f"{stem}_activation_codes_float", codes, "fp32")
        sums = self.emit("AxReduceSum", f"{stem}_activation_sum", {"x": code_fp}, peak_shape, "fp32",
                         {"dim": [2], "keepdims": True, "output_dtype": "fp32"})
        self.group_inputs[key] = (codes, scale, sums)
        return self.group_inputs[key]

    def group_slice(self, stem, source, begin, end):
        tokens, _, width = self.tensors[source].shape
        attrs = {"dims": [1], "starts": [begin], "ends": [end], "steps": [1]}
        return self.emit("AxSlice", stem, {"x": source}, (tokens, end - begin, width),
                         self.tensors[source].dtype, attrs)

    def project(self, name, src, dst, packed, scale, zero):
        rows, groups = scale.shape
        if packed.shape != (rows, groups * 8) or zero.shape != scale.shape:
            raise ValueError(f"Expected G16 asymmetric weights for {name}")
        tokens = self.tensors[src].shape[1]
        codes, act_scales, sums = self.groups(name, src, groups)
        parts = []
        for first in range(0, groups, 8):
            end = min(groups, first + 8)
            count = end - first
            block = f"{name}_block_{first}"
            inputs = self.group_slice(f"{block}_codes", codes, first, end)
            inputs = self.reshape(f"{block}_nhwc", inputs, (1, tokens, 1, count * 16))
            payload = packed.reshape(rows, groups, 8)[:, first:end].transpose(1, 0, 2)
            signed = np.empty((count, rows, 16), dtype=np.int8)
            signed[..., ::2] = (payload & 15).astype(np.int8) - 8
            signed[..., 1::2] = (payload >> 4).astype(np.int8) - 8
            channels = count * rows
            params = {"w": signed.reshape(channels, 16, 1, 1).astype(ml_dtypes.int4),
                      "b": np.zeros(channels, np.int32), "x_scale": np.float32(1),
                      "w_scale": np.ones(channels, np.float32), "r_scale": np.float32(1),
                      "x_zeropoint": np.int32(0), "r_zeropoint": np.int32(0)}
            attrs = {"group": count, "stride": (1, 1), "padding": (0, 0, 0, 0),
                     "dilation": (1, 1), "layout": "NHWC", "output_dtype": "s32", "const_inputs": params}
            raw = self.emit("AxQuantizedConv", f"{block}_dot", {"x": inputs}, (1, tokens, 1, channels),
                            "s32", attrs)
            output_shape = (tokens, count, rows)
            raw = self.reshape(f"{block}_out_groups", raw, output_shape)
            raw = self.cast(f"{block}_dot_float", raw, "fp32")
            group_sum = self.group_slice(f"{block}_sums", sums, first, end)
            offset = self.constant(f"{block}_zeros", (8 - zero[:, first:end].T.astype(np.float32))[None])
            correction = self.binary("AxMul", f"{block}_zero_correction", group_sum, offset, output_shape)
            centered = self.binary("AxAdd", f"{block}_centered", raw, correction, output_shape)
            a = self.group_slice(f"{block}_actscale", act_scales, first, end)
            w = self.constant(f"{block}_weight_scale", np.ascontiguousarray(scale[:, first:end].T[None]))
            multiplier = self.binary("AxMul", f"{block}_multiplier", a, w, output_shape)
            value = self.binary("AxMul", f"{block}_scaled", centered, multiplier, output_shape)
            parts.append(self.emit("AxReduceSum", f"{block}_reduce", {"x": value}, (tokens, 1, rows),
                                   "fp32", {"dim": [1], "keepdims": True, "output_dtype": "fp32"}))
        while len(parts) > 1:
            collected = []
            for index in range(0, len(parts) - 1, 2):
                left, right = parts[index:index + 2]
                collected.append(self.binary("AxAdd", f"{left}_combine", left, right, (tokens, 1, rows)))
            if len(parts) % 2:
                collected.append(parts[-1])
            parts = collected
        target = self.tensors[dst]
        result = self.reshape(f"{name}_reshape", parts[0], target.shape)
        self.cast(f"{name}_output", result, "bf16", output=dst)
