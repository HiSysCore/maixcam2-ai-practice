"""Compile Qwen3.5 vision kernels with the local Pulsar2 Python."""

import argparse
from pathlib import Path
import sys


SHAPES = (
    (256, 1024, 3072), (256, 1024, 1024), (256, 1024, 4096),
    (256, 4096, 1024), (64, 4096, 4096), (64, 4096, 2048),
)


def attention_graph(count):
    from axnn.opset.tensor import Tensor
    from axnn.yasched.onepass_graph import Graph
    from axnn.yasched.onepass_op import SliceableOp

    port = (16, count, 64)
    square = (16, count, count)
    inputs = ["query", "key", "value"]
    outputs = ["output"]
    shapes = {name: port for name in inputs + outputs}
    shapes.update(scores=square, probabilities=square)
    tensors = {name: Tensor(name, shape, "bf16") for name, shape in shapes.items()}
    ops = [
        SliceableOp(type="AxMatMul", name="query_key",
                    attrs={"transposed": True, "output_dtype": "bf16"},
                    inputs_spec={"x": "query", "y": "key"}, outputs_spec={"r": "scores"}),
        SliceableOp(type="AxSoftmax", name="weights", attrs={"dim": -1, "output_dtype": "bf16"},
                    inputs_spec={"x": "scores"}, outputs_spec={"r": "probabilities"}),
        SliceableOp(type="AxMatMul", name="apply_value",
                    attrs={"transposed": False, "output_dtype": "bf16"},
                    inputs_spec={"x": "probabilities", "y": "value"}, outputs_spec={"r": "output"}),
    ]
    return Graph(ops, tensors, inputs, outputs, {}, ddr_tensor=set(inputs + outputs))


def build_static(args, make_graph, save):
    import ml_dtypes
    import numpy as np

    shapes = SHAPES[:4] * 24 + SHAPES[4:]
    if args.part is not None and not 0 <= args.part < len(shapes):
        raise ValueError("Unknown vision projection index")
    weights = np.memmap(args.weights, dtype=ml_dtypes.bfloat16, mode="r")
    if weights.size != sum(width * outputs for _, width, outputs in shapes):
        raise ValueError("Unexpected Qwen3.5 vision weight table size")
    offset = 0
    for i, (tokens, width, outputs) in enumerate(shapes):
        end = offset + width * outputs
        tag = f"projection{i}"
        if (args.part is None or args.part == i) and not (args.output / f"{tag}.axmodel").is_file():
            values = weights[offset:end].reshape(outputs, width).astype(np.float32)
            scale = np.maximum(np.max(np.abs(values), axis=1) / 127, 1e-12)
            codes = np.rint(values / scale[:, None]).clip(-127, 127).astype(np.int8)
            params = {"w": codes, "b": np.zeros(outputs, np.float32), "w_scale": scale}
            graph = make_graph("AxFullyConnected", {"output_dtype": "bf16", "const_inputs": params},
                               (1, tokens, width), (1, tokens, outputs), tokens)
            save(graph, tag, args.output)
        offset = end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=Path, help="Qwen3.5 AX620E toolchain directory with build_head.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--part", type=int, help="compile a single projection index")
    parser.add_argument("--weights", type=Path, help="bake a BF16 vision weight table into INT8 projections")
    parser.add_argument("--attention", action="store_true", help="compile attention alongside the projections")
    args = parser.parse_args()
    sys.path.insert(0, str(args.lab.resolve()))
    from build_head import make_external_head, make_graph, save

    args.output.mkdir(parents=True, exist_ok=True)
    if args.weights:
        build_static(args, make_graph, save)
    else:
        if args.part is not None and not 0 <= args.part < len(SHAPES):
            parser.error("Unknown external projection index")
        for i, (tokens, inputs, outputs) in enumerate(SHAPES):
            if args.part is None or args.part == i:
                save(make_external_head((1, tokens, inputs), outputs), f"linear{i}", args.output)
    if args.attention:
        save(attention_graph(SHAPES[0][0]), "attention", args.output)


if __name__ == "__main__":
    main()
