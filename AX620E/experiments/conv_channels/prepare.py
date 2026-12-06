"""Generate native one-layer 8-bit quantized 1x1 Conv probes."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

CHANNELS = (8, 15, 16, 17, 31, 32, 33, 63, 64, 65)
SIDE = 64


def generate(root, cin, cout):
    case = root / f"i{cin:02d}_o{cout:02d}"
    case.mkdir(parents=True, exist_ok=True)
    # Slice from the same maximal tensors, keeping shared channels numerically identical.
    rng = np.random.default_rng(630)
    x = rng.integers(125, 132, (1, SIDE, SIDE, 65), dtype=np.uint8)[..., :cin].copy()
    weights = rng.integers(-2, 3, (65, 65), dtype=np.int8)[:cout, :cin].copy()
    # U8 input/output centered at 128. All three scales are one.
    inp = helper.make_tensor_value_info("x", TensorProto.UINT8, [1, SIDE, SIDE, cin])
    out = helper.make_tensor_value_info("y", TensorProto.UINT8, [1, SIDE, SIDE, cout])
    w = numpy_helper.from_array(weights.reshape(cout, cin, 1, 1), "w")
    op = helper.make_node("AxQuantizedConv", ["x", "w"], ["y"], name="conv", ksize=[1, 1],
                          stride=[1, 1], dilation=[1, 1], padding=[0, 0, 0, 0], group=1,
                          layout="NHWC", input_dtype="U8", input_scales=[1.0], input_zeropoints=[128],
                          weight_dtype="S8", weight_scales=[1.0] * cout, output_dtype="U8",
                          output_scales=[1.0], output_zeropoints=[128], quant_method=0)
    graph = helper.make_graph([op], "ax-model", [inp], [out], [w], value_info=[inp, out])
    onnx.save(helper.make_model(graph, producer_name="Pulsar2", ir_version=6,
                                opset_imports=[helper.make_opsetid("", 11)]), case / "model.onnx")
    (case / "config.json").write_text(json.dumps(dict(model_type="QuantAxModel", target_hardware="AX620E",
                                                       npu_mode="NPU2", compiler=dict(npu_perf=True))))
    (case / "input").mkdir(exist_ok=True)
    x.tofile(case / "input/x.bin")
    ref = (x.astype(np.int32) - 128) @ weights.astype(np.int32).T + 128
    np.clip(ref, 0, 255).astype(np.uint8).tofile(case / "reference.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--controls", action="store_true", help="Also generate the supplementary fixed-64 slices")
    args = parser.parse_args()
    for ci in CHANNELS:
        for co in CHANNELS:
            generate(args.root, ci, co)
    if args.controls:
        for n in (9, 12, 18, 20, 23, 24, 25, 34, 39, 40, 41, 47, 48, 49, 55, 56, 57):
            generate(args.root, 64, n)
            generate(args.root, n, 64)
