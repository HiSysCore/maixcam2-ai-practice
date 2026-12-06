"""Compile and prepare native S4 input/output AxAdd recurrences for AX620E."""
import argparse
import os
from pathlib import Path

import numpy as np
from axnn.backend import BACKEND
from axnn.opset.tensor import Tensor
from axnn.yasched.llm_builder import llm_utils
from axnn.yasched.onepass_graph import Graph
from axnn.yasched.onepass_op import SliceableOp


def packed(values):
    v = (values.ravel() & 15).astype(np.uint8)
    if v.size % 2:
        v = np.append(v, np.uint8(0))
    return v[::2] | (v[1::2] << 4)


def build(root, rows, steps, n):
    case = root / f"r{rows}_s{steps}_n{n:02d}"
    directory = case / "build"
    directory.mkdir(parents=True, exist_ok=True)
    os.chdir(directory)
    shape = (1, rows, n)
    factors = (1, rows, 1) if rows > 1 else shape
    tensors = {k: Tensor(k, s, "s4") for k, s in [("x", shape), ("a", factors), ("b", factors)]}
    # Packed odd-length rows need a byte-aligned starting address in DDR.
    pitch = 1 << (n - 1).bit_length()
    if rows > 1 and pitch != n:
        tensors["x"] = Tensor("x", shape, "s4", bit_strides=(4*rows*pitch, 4*pitch, 4))
    ops = []
    src = "x"
    for i in range(2 * steps):
        dst = "y" if i == 2 * steps - 1 else f"v{i}"
        tensors[dst] = Tensor(dst, shape, "s4")
        if rows > 1 and pitch != n:
            tensors[dst] = Tensor(dst, shape, "s4", bit_strides=(4*rows*pitch, 4*pitch, 4))
        ops.append(SliceableOp(type="AxAdd", name=f"add{i}", inputs_spec={"x": src, "y": "ab"[i%2]},
                               outputs_spec={"r": dst}, attrs={"output_dtype": "s4", "const_inputs": {}}))
        src = dst
    graphs = {"decode": Graph(ops, tensors, ["x", "a", "b"], ["y"], {}, ddr_tensor={"x", "a", "b", "y"})}
    schedule = llm_utils.compile_graphs(graphs, "compiled", BACKEND.AX620E, npu_mode=1)
    llm_utils.construct_axmodel(graphs, schedule, "compiled", directory, BACKEND.AX620E, npu_mode=1)

    for sample in ("input", "check"):
        path = case / sample
        path.mkdir(exist_ok=True)
        seed = 620 if sample == "input" else 905
        values = []
        for idx, (name, s) in enumerate([("x", shape), ("a", factors), ("b", factors)]):
            rng = np.random.default_rng(seed + idx)
            a = rng.integers(-3, 4, size=(1, rows, max(s[-1], 130)), dtype=np.int16)[..., :s[-1]].copy()
            if sample == "check" and name == "b":
                a = -values[1]
            values.append(a)
            payload = packed(np.pad(a, ((0, 0), (0, 0), (0, pitch - n)))) if name == "x" and rows > 1 and pitch != n else packed(a)
            # This AXEngine version advertises one byte per logical INT4 I/O element.
            buf = np.zeros(a.size, np.uint8)
            buf[:len(payload)] = payload
            buf.tofile(path / f"{name}.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("rows", type=int)
    parser.add_argument("steps", type=int)
    parser.add_argument("lengths", type=int, nargs="+")
    args = parser.parse_args()
    root = args.root.resolve()
    for n in args.lengths:
        try:
            build(root, args.rows, args.steps, n)
        except Exception as exc:
            case = root / f"r{args.rows}_s{args.steps}_n{n:02d}"
            (case / "rejected.txt").write_text(f"{type(exc).__name__}: {exc}\n")
