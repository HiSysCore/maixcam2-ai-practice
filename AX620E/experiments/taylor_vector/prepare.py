"""Generate equal-depth FP32 Taylor probes with n contiguous runtime elements."""
import argparse
import io
import json
import math
import tarfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def make(directory, n, degree=30):
    case = directory / f"n{n:02d}"
    case.mkdir(parents=True, exist_ok=True)
    shape = [1, n]
    def constant(name, value):
        return numpy_helper.from_array(np.asarray(value, dtype=np.float32), name)
    coefficients = [constant(f"c{k}", 16**k / math.factorial(k)) for k in range(degree + 1)]
    nodes = [helper.make_node("Mul", ["x", "inv16"], ["z"], name="rescale")]
    previous = f"c{degree}"
    for k in reversed(range(degree)):
        product = f"product{k}"
        total = f"sum{k}" if k else "y"
        nodes.append(helper.make_node("Mul", ["z", previous], [product], name=f"mul{k}"))
        nodes.append(helper.make_node("Add", [product, f"c{k}"], [total], name=f"add{k}"))
        previous = total
    graph = helper.make_graph(nodes, f"exp_taylor_{degree}",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
                              coefficients + [constant("inv16", 1/16)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, case / "model.onnx")
    # Use prefixes so changing n preserves the workload on every existing position.
    rng = np.random.default_rng(620)
    inputs = rng.uniform(8, 16, size=(6, 20)).astype(np.float32)
    inputs[4, :2] = [16, 8]
    inputs[5, :2] = [8, 16]
    archive_path = case / "calibration.tar"
    with tarfile.open(archive_path, "w") as archive:
        for i, sample in enumerate(inputs[:4]):
            stream = io.BytesIO()
            np.save(stream, sample[:n].reshape(shape))
            entry = tarfile.TarInfo(f"{i}.npy")
            entry.size = stream.tell()
            stream.seek(0)
            archive.addfile(entry, stream)
    for i, sample in enumerate(inputs[4:]):
        folder = case / f"sample{i}"
        folder.mkdir(exist_ok=True)
        sample[:n].tofile(folder / "x.bin")
    config = {"target_hardware": "AX620E", "npu_mode": "NPU2", "compiler": {"npu_perf": True},
              "quant": {"input_configs": [{"tensor_name": "x", "calibration_dataset": str(archive_path.resolve()),
                        "calibration_format": "Numpy", "calibration_size": 4}],
                        "layer_configs": [{"start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"],
                                           "data_type": "FP32"}]}}
    (case / "config.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--degree", type=int, choices=(30, 80), default=30)
    args = parser.parse_args()
    for n in range(2, 21):
        make(args.root, n, args.degree)
