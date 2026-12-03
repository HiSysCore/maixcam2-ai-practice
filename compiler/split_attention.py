"""Expose the pre-MLP residual and normalized input of a compiled decoder layer."""
from collections import defaultdict
from dataclasses import replace

from axnn.opset.tensor import Tensor
from axnn.yasched.onepass_op import SliceableOp


def stop_at_mlp(graph):
    operators = {op.name: op for op in graph.ops}
    normalized = operators["mlp.gate_proj_0"].inputs_spec["x"]
    down = operators["mlp.down_proj_0"].outputs_spec["r"]
    (residual,) = set(operators["mlp.res_add_0"].inputs_spec.values()) - {down}
    tensors = dict(graph.tensors)
    ops = list(graph.ops)
    outputs = [name for name in graph.outputs if name != "output"]
    for src, dst in ((normalized, "mlp_input"), (residual, "layer_residual")):
        spec = graph.tensors[src]
        tensors[dst] = Tensor(dst, spec.shape, spec.dtype)
        ops.append(SliceableOp(type="assign", name=dst,
                               attrs={"starts": [0], "ends": [spec.shape[-1]], "steps": [1], "dims": [-1],
                                      "output_shape": spec.shape},
                               inputs_spec={"x": src}, outputs_spec={"r": dst}))
        outputs.append(dst)

    producers = defaultdict(list)
    for index, op in enumerate(ops):
        for name in op.outputs_spec.values():
            producers[name].append(index)

    pending = list(outputs)
    visited = set(graph.inputs) | set(graph.constants)
    needed = set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        if not producers[name]:
            raise ValueError(f"The decoder has no producer for {name}")
        for index in producers[name]:
            needed.add(index)
            pending.extend(ops[index].inputs_spec.values())

    active = [ops[index] for index in sorted(needed)]
    used = set(graph.inputs) | set(outputs)
    for op in active:
        used.update(op.inputs_spec.values())
        used.update(op.outputs_spec.values())
    return replace(graph, ops=active, inputs=sorted(graph.inputs), outputs=sorted(outputs),
                   tensors={name: tensors[name] for name in used},
                   constants={name: value for name, value in graph.constants.items() if name in used},
                   ddr_tensor=(graph.ddr_tensor & used) | set(graph.inputs) | set(outputs),
                   rtv_tensor=graph.rtv_tensor & used)
