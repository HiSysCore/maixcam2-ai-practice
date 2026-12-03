"""Lower asymmetric G16 INT4 to signed INT4 fully connected and reductions."""
from dataclasses import replace
import re

import ml_dtypes
import numpy as np
from axnn.opset.tensor import Tensor
from axnn.yasched.onepass_op import SliceableOp


_PROJECTION = re.compile(r"mlp\.(gate_proj|up_proj|down_proj)_(?:\d+)$")


class GroupProjection:
    def __init__(self, graph):
        self.tensors = dict(graph.tensors)
        self.constants = dict(graph.constants)
        self.ops = []
        self.group_inputs = {}

    def emit(self, kind, name, inputs, shape, dtype, attrs, *, output=None):
        output = output or name
        self.tensors[output] = Tensor(output, shape, dtype)
        self.ops.append(SliceableOp(type=kind, name=name, attrs=attrs,
                                    inputs_spec=inputs, outputs_spec={"r": output}))
        return output

    def reshape(self, name, src, shape, *, output=None):
        return self.emit("AxReshape", name, {"x": src}, shape, self.tensors[src].dtype,
                         {"shape": list(shape)}, output=output)

    def prepare_inputs(self, stem, src, groups, width):
        key = (src, groups, width)
        if key in self.group_inputs:
            return self.group_inputs[key]
        shape = self.tensors[src].shape
        if len(shape) != 3 or shape[0] != 1 or shape[-1] != groups * width:
            raise ValueError(f"Unexpected input shape for {stem}: {shape}")
        tokens = shape[1]
        inp = self.reshape(f"{stem}_groups", src, (tokens, groups, width))
        reduced_shape = (tokens, groups, 1)
        sums = self.emit("AxReduceSum", f"{stem}_group_sum", {"x": inp}, reduced_shape, "bf16",
                         {"dim": [2], "keepdims": True, "output_dtype": "bf16"})
        minus_one = "g16_minus_one"
        self.tensors[minus_one] = Tensor(minus_one, (1,), "bf16")
        self.constants[minus_one] = np.array([-1], dtype=ml_dtypes.bfloat16)
        negative = self.emit("AxMul", f"{stem}_negative_sum", {"x": sums, "y": minus_one}, reduced_shape,
                             "bf16", {"output_dtype": "bf16"})
        extended = self.emit("AxConcat", f"{stem}_extended_groups", {"xs.0": inp, "xs.1": negative},
                             (tokens, groups, width + 1), "bf16", {"dim": 2})
        cuts = []
        for group in range(groups):
            cuts.append(self.emit("AxSlice", f"{stem}_group_{group}", {"x": extended}, (tokens, 1, width + 1),
                                  "bf16", {"dims": [1], "starts": [group], "ends": [group + 1], "steps": [1]}))
        self.group_inputs[key] = cuts
        return cuts

    def project(self, name, src, dst, packed, scale, zero):
        rows, groups = scale.shape
        width = packed.shape[1] * 2 // groups
        if width != 16 or zero.shape != scale.shape:
            raise ValueError(f"Expected G16 weights with an original zero for each scale: {name}")
        tokens = self.tensors[src].shape[1]
        target = self.tensors[dst]
        parts = []
        inputs = self.prepare_inputs(name, src, groups, width)
        bias = np.zeros(rows, dtype=np.float32)
        for group, inp in enumerate(inputs):
            codes = packed[:, group * 8:(group + 1) * 8]
            signed = np.empty((rows, width + 1), dtype=np.int8)
            signed[:, :width:2] = (codes & 15).astype(np.int8) - 8
            signed[:, 1:width:2] = (codes >> 4).astype(np.int8) - 8
            # The added input is -sum(x), so this nibble represents every z in [0, 15].
            signed[:, width] = zero[:, group].astype(np.int8) - 8
            const = {"w": signed.astype(ml_dtypes.int4), "w_scale": scale[:, group].copy(), "b": bias}
            part = self.emit("AxFullyConnected", f"{name}_fc_{group}", {"x": inp}, (tokens, 1, rows),
                             "fp32", {"output_dtype": "fp32", "const_inputs": const})
            parts.append(part)
        stacked = self.emit("AxConcat", f"{name}_concatenate_partials",
                            {f"xs.{i}": value for i, value in enumerate(parts)},
                            (tokens, groups, rows), "fp32", {"dim": 1})
        complete = self.emit("AxReduceSum", f"{name}_reduce_groups", {"x": stacked}, (tokens, 1, rows),
                             target.dtype, {"dim": [1], "keepdims": True, "output_dtype": "bf16"})
        self.reshape(f"{name}_output", complete, target.shape, output=dst)

    def finish(self, graph):
        return replace(graph, ops=self.ops, tensors=self.tensors, constants=self.constants,
                       ddr_tensor=graph.ddr_tensor | set(self.constants))


def lower_group_projections(graph, checkpoint, layer, projection_type=GroupProjection):
    rewrite = projection_type(graph)
    count = 0
    for op in graph.ops:
        projection = _PROJECTION.fullmatch(op.name)
        if not projection or op.type != "AxGroupQuantizedWeightFullyConnected":
            rewrite.ops.append(op)
            continue
        name = f"model.layers.{layer}.mlp.{projection[1]}"
        rewrite.project(op.name, op.inputs_spec["x"], op.outputs_spec["r"], *checkpoint.components(name))
        count += 1
    if count != 3:
        raise ValueError(f"Layer {layer}: expected three G16 MLP projections, got {count}")
    return rewrite.finish(graph)
