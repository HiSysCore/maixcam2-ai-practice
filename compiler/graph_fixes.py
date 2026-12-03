"""AX620E rewrites for the local G16 checkpoint and short verification batches."""
from dataclasses import replace
import re

import ml_dtypes
import numpy as np
from axnn.opset.tensor import Tensor
from axnn.yasched.onepass_op import SliceableOp


_MLP = re.compile(r"mlp\.(gate_proj|up_proj|down_proj)_(?:\d+)$")


def fp32_recurrent_state(graph):
    """Keep the GDN recurrent matrix at its internal FP32 precision across decode steps."""
    ops = {op.name: op for op in graph.ops}
    reshape_in = ops["linear_attn.load_recurrent_state_0"]
    reshape_out = ops["linear_attn.recurrent_state_flat_0"]
    touch = ops["linear_attn.v_cache_noop_slice_0"]
    casts = (ops["linear_attn.recurrent_state_cast_0"], ops["linear_attn.v_cache_noop_cast_0"])
    alias = {op.outputs_spec["r"]: op.inputs_spec["x"] for op in casts}
    promoted = ("V_cache", "V_cache_out", reshape_in.outputs_spec["r"], reshape_out.outputs_spec["r"],
                touch.outputs_spec["r"])
    tensors = {name: tensor for name, tensor in graph.tensors.items() if name not in alias}
    for name in promoted:
        original = tensors[name]
        tensors[name] = Tensor(name, original.shape, "fp32")
    operations = []
    for op in graph.ops:
        if op.name in {cast.name for cast in casts}:
            continue
        inputs = {key: alias.get(name, name) for key, name in op.inputs_spec.items()}
        operations.append(replace(op, inputs_spec=inputs))
    return replace(graph, ops=operations, tensors=tensors,
                   ddr_tensor=graph.ddr_tensor - alias.keys(), rtv_tensor=graph.rtv_tensor - alias.keys())


def zero_point_correction(graph, calibration, layer, *, accumulation="fp32"):
    """Compute s(q-8)X with W4, then add s(8-z) times each input-group sum."""
    tensors = dict(graph.tensors)
    operations = []
    sums = {}
    found = 0
    for op in graph.ops:
        name = _MLP.fullmatch(op.name)
        if op.type != "AxGroupQuantizedWeightFullyConnected" or not name:
            operations.append(op)
            continue
        found += 1
        path = f"model.layers.{layer}.mlp.{name[1]}"
        packed, source_scale, zeros = calibration.components(path)
        x_name = op.inputs_spec["x"]
        r_name = op.outputs_spec["r"]
        x_shape = tensors[x_name].shape
        group = (packed.shape[1] * 2) // source_scale.shape[1]
        groups = source_scale.shape[1]
        if x_shape[-1] != groups * group:
            raise ValueError(f"Mismatched source dimensions for {path}")

        if x_name not in sums:
            group_view = f"{op.name}_view_groups"
            group_sum = f"{op.name}_sum_groups"
            view_shape = (*x_shape[:-1], groups, group)
            sum_shape = (*x_shape[:-1], groups)
            tensors[group_view] = Tensor(group_view, view_shape, tensors[x_name].dtype)
            tensors[group_sum] = Tensor(group_sum, sum_shape, "bf16")
            operations += [
                SliceableOp(type="AxReshape", name=group_view, attrs={"shape": list(view_shape)},
                            inputs_spec={"x": x_name}, outputs_spec={"r": group_view}),
                SliceableOp(type="AxReduceSum", name=group_sum,
                            attrs={"dim": [len(view_shape) - 1], "keepdims": False, "output_dtype": "bf16"},
                            inputs_spec={"x": group_view}, outputs_spec={"r": group_sum}),
            ]
            sums[x_name] = group_sum

        primary = f"{op.name}_signed_output"
        corrected = f"{op.name}_offset_output"
        tensors[primary] = Tensor(primary, tensors[r_name].shape, accumulation)
        tensors[corrected] = Tensor(corrected, tensors[r_name].shape, accumulation)
        operations.append(replace(op, attrs={**op.attrs, "output_dtype": accumulation},
                                  outputs_spec={"r": primary}))
        # Scale and zero point are the checkpoint's original per-output/per-group values.
        offset = (source_scale * (8 - zeros.astype(np.float32))).astype(ml_dtypes.bfloat16)
        constants = {"w": offset, "w_scale": np.ones(offset.shape[0], dtype=np.float32),
                     "b": np.zeros(offset.shape[0], dtype=np.float32)}
        operations += [
            SliceableOp(type="AxFullyConnected", name=f"{op.name}_zero_correction",
                        attrs={"output_dtype": accumulation, "const_inputs": constants},
                        inputs_spec={"x": sums[x_name]}, outputs_spec={"r": corrected}),
            SliceableOp(type="AxAdd", name=f"{op.name}_restore_asymmetry",
                        attrs={"output_dtype": op.attrs["output_dtype"]},
                        inputs_spec={"x": primary, "y": corrected}, outputs_spec={"r": r_name}),
        ]
    if found != 3:
        raise ValueError(f"Layer {layer}: expected three inherited W4 projections, found {found}")
    return replace(graph, ops=operations, tensors=tensors)


def split_token_norms(graph):
    """Keep the working one-token RMSNorm shape in a 2- or 4-position graph."""
    tensors = dict(graph.tensors)
    operations = []
    changed = 0
    for op in graph.ops:
        if op.type != "AxQuantizedRMSNorm":
            operations.append(op)
            continue
        src = op.inputs_spec["x"]
        dst = op.outputs_spec["r"]
        shape = tensors[src].shape
        if len(shape) != 3 or shape[1] not in (2, 4):
            operations.append(op)
            continue
        parts = {}
        changed += 1
        for index in range(shape[1]):
            item = f"{op.name}_token_{index}"
            normalized = f"{item}_norm"
            tensors[item] = Tensor(item, (shape[0], 1, shape[2]), tensors[src].dtype)
            tensors[normalized] = Tensor(normalized, tensors[item].shape, tensors[dst].dtype)
            operations += [
                SliceableOp(type="AxSlice", name=item,
                            attrs={"dims": [1], "starts": [index], "ends": [index + 1], "steps": [1]},
                            inputs_spec={"x": src}, outputs_spec={"r": item}),
                replace(op, name=normalized, inputs_spec={"x": item}, outputs_spec={"r": normalized}),
            ]
            parts[f"xs.{index}"] = normalized
        operations.append(SliceableOp(type="AxConcat", name=f"{op.name}_join_norms",
                                      attrs={"dim": 1}, inputs_spec=parts, outputs_spec={"r": dst}))
    if changed:
        print(f"Split {changed} short-batch RMSNorms into single-token operators", flush=True)
    return replace(graph, ops=operations, tensors=tensors)
