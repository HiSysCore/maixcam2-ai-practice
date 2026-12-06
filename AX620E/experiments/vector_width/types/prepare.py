"""Build a typed QuantAxModel for the same FP32-interface, depth-paired recurrence."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper


def generate(root, dtype, rows, steps, n, workload="mixed"):
    label = dtype if workload == "mixed" else f"{dtype}_{workload}"
    folder = root / label / f"r{rows}_s{steps}_n{n:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    activation = [1, rows, n]
    factor = [1, rows, 1] if rows > 1 else activation
    types = {"S8": TensorProto.INT8, "BF16": TensorProto.BFLOAT16, "S4": 22}
    def port(name, tp, shape):
        return helper.make_tensor_value_info(name, tp, shape)
    inputs, values, nodes = [], [], []
    for name, shape in [("x", activation), ("a", factor), ("b", factor)]:
        inputs.append(port(name, TensorProto.FLOAT, shape))
        nodes.append(helper.make_node("AxCast", [name], [name + "v"], name="cast_" + name, to=dtype))
        values.append(port(name + "v", types[dtype], shape))
    prev = "xv"
    op_a = "AxAdd" if workload == "add" else "AxMul"
    op_b = "AxMul" if workload == "mul" else "AxAdd"
    for j in range(steps):
        for op, operand, out in [(op_a, "av", f"p{j}"), (op_b, "bv", f"s{j}")]:
            nodes.append(helper.make_node(op, [prev, operand], [out], name=out, output_dtype=dtype))
            values.append(port(out, types[dtype], activation))
            prev = out
    nodes.append(helper.make_node("AxCast", [prev], ["y"], name="cast_y", to="FP32"))
    output = port("y", TensorProto.FLOAT, activation)
    graph = helper.make_graph(nodes, "ax-model", inputs, [output], value_info=inputs + values + [output])
    model = helper.make_model(graph, producer_name="Pulsar2", opset_imports=[helper.make_opsetid("", 11)], ir_version=6)
    onnx.save(model, folder / "typed.onnx")
    config = {"model_type": "QuantAxModel", "target_hardware": "AX620E", "npu_mode": "NPU2",
              "compiler": {"npu_perf": True}}
    (folder / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(212)
    if dtype == "BF16":
        x = rng.uniform(-1, 1, activation)
        a = rng.uniform(.97, 1.01, factor)
        b = rng.uniform(-.01, .01, factor)
    else:
        x = rng.integers(-3, 4, activation)
        a = rng.integers(-1, 2, factor)
        b = rng.integers(-2, 3, factor)
        if workload == "mul":
            a = rng.choice([-1, 0, 1], size=factor)
            b = rng.choice([-1, 1], size=factor)
        if dtype == "S4":
            b[a == 1] = 0
    target = folder / "input"
    target.mkdir(exist_ok=True)
    for name, arr in [("x", x), ("a", a), ("b", b)]:
        arr.astype(np.float32).tofile(target / (name + ".bin"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dtype", choices=["S8", "S4", "BF16"])
    parser.add_argument("rows", type=int)
    parser.add_argument("steps", type=int)
    parser.add_argument("lengths", type=int, nargs="+")
    parser.add_argument("--workload", choices=["mixed", "mul", "add"], default="mixed")
    args = parser.parse_args()
    for length in args.lengths:
        generate(args.root, args.dtype, args.rows, args.steps, length, args.workload)
