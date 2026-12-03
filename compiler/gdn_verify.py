"""Build a two-position Gated DeltaNet layer from its supported decode transition."""
from dataclasses import replace

from axnn.opset.tensor import Tensor
from axnn.yasched.onepass_op import SliceableOp


def unroll_two(graph):
    """Use both recurrence states, then run the residual MLP on both positions."""
    tensors = {}
    ops = []
    constants = graph.constants
    tensors.update({name: graph.tensors[name] for name in constants})
    state = ("K_cache", "V_cache")
    for name in graph.inputs:
        original = graph.tensors[name]
        shape = original.shape if name in state else (original.shape[0], 2, *original.shape[2:])
        tensors[name] = Tensor(name, shape, original.dtype)

    position_norm = next(op for op in graph.ops if op.name == "post_attention_layernorm_0")
    residual = position_norm.inputs_spec["x"]
    normalized = position_norm.outputs_spec["r"]
    split = graph.ops.index(position_norm) + 1
    prefix, suffix = graph.ops[:split], graph.ops[split:]
    if not suffix or not all(op.name.startswith("mlp.") for op in suffix):
        raise ValueError("Unexpected attention/MLP boundary")

    middle = {residual: [], normalized: []}
    before = {}
    saved_state = {}
    for step in range(2):
        variables = {name: name for name in constants}
        for name in graph.inputs:
            if name in state:
                variables[name] = before.get(name, name)
                continue
            item = f"{name}_position_{step}"
            original = graph.tensors[name]
            tensors[item] = Tensor(item, original.shape, original.dtype)
            ops.append(SliceableOp(type="AxSlice", name=item,
                                   attrs={"dims": [1], "starts": [step], "ends": [step + 1], "steps": [1]},
                                   inputs_spec={"x": name}, outputs_spec={"r": item}))
            variables[name] = item
        for name in state:
            output = f"{name}_out"
            variables[output] = output if step else f"{output}_intermediate"

        def remap(name):
            new_name = variables.setdefault(name, f"{name}_position_{step}")
            if new_name not in tensors:
                original = graph.tensors[name]
                tensors[new_name] = Tensor(new_name, original.shape, original.dtype)
            return new_name

        for op in prefix:
            ops.append(replace(op, name=f"{op.name}_position_{step}",
                               inputs_spec={port: remap(name) for port, name in op.inputs_spec.items()},
                               outputs_spec={port: remap(name) for port, name in op.outputs_spec.items()}))
        for name, parts in middle.items():
            parts.append(variables[name])
        before = {name: variables[f"{name}_out"] for name in state}
        if step == 0:
            saved_state = before

    def batch(name):
        if name not in tensors:
            original = graph.tensors[name]
            if len(original.shape) != 3 or original.shape[:2] != (1, 1):
                raise ValueError(f"Unexpected MLP tensor shape for {name}: {original.shape}")
            tensors[name] = Tensor(name, (1, 2, original.shape[-1]), original.dtype)
        return name

    for name, parts in middle.items():
        ops.append(SliceableOp(type="AxConcat", name=f"{name}_positions", attrs={"dim": 1},
                               inputs_spec={"xs.0": parts[0], "xs.1": parts[1]}, outputs_spec={"r": batch(name)}))
    for op in suffix:
        ops.append(replace(op, inputs_spec={port: batch(name) for port, name in op.inputs_spec.items()},
                           outputs_spec={port: batch(name) for port, name in op.outputs_spec.items()}))
    outputs = list(graph.outputs)
    for name, src in saved_state.items():
        dst = f"{name}_out_position_0"
        shape = tensors[src].shape
        tensors[dst] = Tensor(dst, shape, tensors[src].dtype)
        ops.append(SliceableOp(type="assign", name=dst, attrs={"starts": [0], "ends": [shape[-1]],
                                   "steps": [1], "dims": [-1], "output_shape": shape},
                               inputs_spec={"x": src}, outputs_spec={"r": dst}))
        outputs.append(dst)
    ddr = set(graph.inputs) | set(outputs) | set(constants)
    return replace(graph, ops=ops, tensors=tensors, outputs=sorted(outputs), ddr_tensor=ddr)
