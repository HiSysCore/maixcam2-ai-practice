"""Generate equal-I/O Conv chains for probing spatial scaling on AX620E."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

DEPTHS = (2, 18)
WIDTHS = (1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65)


def shapes():
    cases = {(32, h, w) for h in (1, 64) for w in WIDTHS}
    cases.update((32, h, 256//h) for h in (1,2,4,8,16,32,64,128,256))
    cases.update((c, 16, w) for c in (32,64,128) for w in (4,16,64,256))
    return sorted(cases)


def build(root, c, h, w, depth):
    folder = root / f"c{c}_h{h}_w{w}_d{depth}"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(630+c)
    had = np.ones((1,1), np.int8)
    while len(had) < c:
        had = np.block([[had, had], [had, -had]])
    # The two dense transforms compose to a channel permutation with sign flips.
    wa = (had * rng.choice([-1,1], c)).astype(np.int8)
    wb = (wa.T[rng.permutation(c), :] * rng.choice([-1,1], (c,1))).astype(np.int8)
    initial = [numpy_helper.from_array(weight.reshape(c,c,1,1), name)
               for name,weight in (("wa",wa),("wb",wb))]
    x = np.random.default_rng(623).integers(-1,2,(1,h,w,c), dtype=np.int8)
    nodes = []
    ports = [helper.make_tensor_value_info("x", TensorProto.UINT8, list(x.shape))]
    ref = x.astype(np.int32)
    for i in range(depth):
        name = "y" if i == depth-1 else f"v{i}"
        scale = 1/c if i%2 else 1.0
        nodes.append(helper.make_node("AxQuantizedConv", [ports[-1].name, "wb" if i%2 else "wa"], [name],
                                      name=f"conv{i}", ksize=[1,1], stride=[1,1], dilation=[1,1],
                                      padding=[0,0,0,0], group=1, layout="NHWC", input_dtype="U8",
                                      input_scales=[1.0], input_zeropoints=[128], weight_dtype="S8",
                                      weight_scales=[scale]*c, output_dtype="U8", output_scales=[1.0],
                                      output_zeropoints=[128], quant_method=0))
        ports.append(helper.make_tensor_value_info(name, TensorProto.UINT8, list(x.shape)))
        ref = ref @ (wb if i%2 else wa).astype(np.int32).T
        if i%2:
            assert np.all(ref % c == 0)
            ref //= c
        assert ref.min() >= -128 and ref.max() <= 127
    g=helper.make_graph(nodes, "ax-model", [ports[0]], [ports[-1]], initial, value_info=ports)
    onnx.save(helper.make_model(g,producer_name="Pulsar2",ir_version=6,
                                opset_imports=[helper.make_opsetid("",11)]),folder/"model.onnx")
    cfg = dict(model_type="QuantAxModel",target_hardware="AX620E",npu_mode="NPU2",compiler=dict(npu_perf=True))
    (folder/"config.json").write_text(json.dumps(cfg))
    (folder/"input").mkdir(exist_ok=True)
    (x.astype(np.int16)+128).astype(np.uint8).tofile(folder/"input/x.bin")
    (ref+128).astype(np.uint8).tofile(folder/"reference.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--height-controls", action="store_true", help="Include the matched W=15..18 experiments")
    args = parser.parse_args()
    cases = set(shapes())
    if args.height_controls:
        cases.update((32, h, w) for h in (16,32,64,128) for w in (15,16,17,18))
    for c,h,w in sorted(cases):
        for d in DEPTHS:
            build(args.root,c,h,w,d)
