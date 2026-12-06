"""Prepare a dependent FP32 recurrence; vary inner length and number of recurrence steps."""
import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper


def generate(root, rows, steps, n):
    d = root / f"r{rows}_s{steps}_n{n:02d}"
    d.mkdir(parents=True, exist_ok=True)
    xshape = [1, rows, n]
    # R=1 uses full vectors for both operands; R>1 broadcasts row-specific scalars.
    other = [1, rows, 1] if rows > 1 else xshape
    ports = {name: helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
             for name, shape in (("x", xshape), ("a", other), ("b", other), ("y", xshape))}
    nodes = []
    prev = "x"
    for j in range(steps):
        out = "y" if j + 1 == steps else f"s{j}"
        nodes += [helper.make_node("Mul", [prev, "a"], [f"p{j}"], name=f"mul{j}"),
                  helper.make_node("Add", [f"p{j}", "b"], [out], name=f"add{j}")]
        prev = out
    graph = helper.make_graph(nodes, d.name, [ports[k] for k in ("x", "a", "b")], [ports["y"]])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, d / "model.onnx")

    sample = d / "input"
    sample.mkdir(exist_ok=True)
    configs = []
    for seed, name, shape, lo, hi in [(211, "x", xshape, -1, 1), (213, "a", other, 0.99, 1.001),
                                     (215, "b", other, -0.005, 0.005)]:
        rng = np.random.default_rng(seed)
        path = d / f"{name}.tar"
        with tarfile.open(path, "w") as tar:
            for i in range(3):
                arr = rng.uniform(lo, hi, (1, rows, max(n, 64))).astype("float32")[:, :, :shape[-1]].copy()
                if i == 2:
                    arr.tofile(sample / f"{name}.bin")
                else:
                    buf = io.BytesIO()
                    np.save(buf, arr)
                    entry = tarfile.TarInfo(f"{i}.npy")
                    entry.size = buf.tell()
                    buf.seek(0)
                    tar.addfile(entry, buf)
        configs.append(dict(tensor_name=name, calibration_dataset=str(path.resolve()),
                            calibration_format="Numpy", calibration_size=2))
    cfg = {"target_hardware": "AX620E", "npu_mode": "NPU2", "compiler": {"npu_perf": True},
           "quant": {"input_configs": configs, "layer_configs": [
                {"start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"], "data_type": "FP32"}]}}
    (d / "config.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("rows", type=int)
    parser.add_argument("steps", type=int)
    parser.add_argument("lengths", type=int, nargs="+")
    args = parser.parse_args()
    for n in args.lengths:
        generate(args.root, args.rows, args.steps, n)
