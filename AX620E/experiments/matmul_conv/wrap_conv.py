"""Add layout adapters so the 1x1 Conv has the original MatMul's row-major ABI."""
import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from prepare import SIZES


def make_pair(root, h, w, k, n):
    m = h * w
    key = f"m{m}_k{k}_n{n}_fixed"
    mm = root / (key + "_mm")
    conv = root / (key + "_conv")
    dest = root / "same_io" / (key + "_conv")
    dest.mkdir(exist_ok=True, parents=True)
    model = onnx.load(conv / "model.onnx")
    graph = model.graph
    del graph.input[:]
    del graph.output[:]
    graph.input.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, [m, k]))
    graph.output.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, [m, n]))
    for name, shape in [("in_shape", [1, k, h, w]), ("out_shape", [n, m])]:
        graph.initializer.append(numpy_helper.from_array(np.array(shape, np.int64), name))
    nodes = [
        helper.make_node("Transpose", ["x"], ["xt"], perm=[1, 0]),
        helper.make_node("Reshape", ["xt", "in_shape"], ["xc"]),
        helper.make_node("Conv", ["xc", "w"], ["yc"], kernel_shape=[1, 1]),
        helper.make_node("Reshape", ["yc", "out_shape"], ["flat"]),
        helper.make_node("Transpose", ["flat"], ["y"], perm=[1, 0]),
    ]
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, dest / "model.onnx")
    shutil.copyfile(mm / "config.json", dest / "config.json")
    for i in range(2):
        shutil.copytree(mm / f"sample{i}", dest / f"sample{i}", dirs_exist_ok=True)
        shutil.copyfile(mm / f"ref{i}.npy", dest / f"ref{i}.npy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for dims in SIZES:
        make_pair(args.root, *dims)
