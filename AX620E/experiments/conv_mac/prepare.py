"""Generate directional 1x1 probes and matched, same-I/O Conv chains."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def groups():
    # (H, W, K, N, Kh, Kw, depth). A chain is square, so it does not mix
    # the two directions of a rectangular convolution.
    for h, w in ((64, 64), (8, 128)):
        yield f"equal_{h}x{w}", [(h,w,k,n,1,1,1) for k,n in ((32,128),(64,64),(128,32))]
    for axis in ("k", "n"):
        for h, w in ((64,64), (8,128)):
            ns = (16,24,32,33,48,64,65,80,96,112,128,129,160,192,256)
            for i in (0, 8):
                yield f"{axis}_{h}x{w}_{i}", [(h,w,n,64,1,1,1) if axis == "k" else (h,w,64,n,1,1,1)
                                              for n in ns[i:i+8]]
    yield "deep_k", [(8,32,k,32,1,1,1) for k in (128,256,384,512,768,1024,1536,2048)]
    for c in (32,64):
        yield f"taps_c{c}", [(16,256,c,c,kh,kw,d) for kh,kw in ((1,1),(1,3),(3,1),(3,3)) for d in (2,10)]
    for h in (32,64):
        for kh, kw in ((1,1),(3,3)):
            yield f"width_{h}_{kh}x{kw}", [(h,w,32,32,kh,kw,d) for w in (15,16,17,18) for d in (2,10)]


def split_controls():
    for w, n in ((32,32), (64,64)):
        yield f"split_w{w}_n{n}", [(8,w,k,n,1,1,1) for k in (512,544,560,575,576,577,592,608,640)]


def kernel_controls():
    for c in (32,64):
        for i, widths in enumerate(((7,8,9,10), (15,16,17,18), (23,24,25,26), (31,32,33,34))):
            yield f"spatial_c{c}_{i}", [(64,w,c,c,3,3,d) for w in widths for d in (2,10)]


def case_id(h, w, k, n, kh, kw, depth):
    return f"h{h}_w{w}_k{k}_n{n}_t{kh}x{kw}_d{depth}"


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(folder, h, w, k, n, kh, kw, depth):
    (folder / "input").mkdir(parents=True, exist_ok=True)
    x = np.random.default_rng(623).integers(-2, 3, (1,h,w,k), dtype=np.int8)
    weights = []
    # Use two dense, nontrivial constant kernels. Scales of exactly 1 avoid
    # reliance on the backend's tie-breaking rule. Model U8 saturation exactly.
    for seed in (630,631)[:min(2,depth)]:
        weights.append((np.random.default_rng(seed).integers(0,2,(n,k,kh,kw),dtype=np.int8)*2-1))
    initial = [numpy_helper.from_array(weight, f"w{i}") for i,weight in enumerate(weights)]
    ph, pw = kh//2, kw//2
    ports = [helper.make_tensor_value_info("x", TensorProto.UINT8, list(x.shape))]
    ref = x.astype(np.int32)
    nodes = []
    for i in range(depth):
        name = "y" if i == depth-1 else f"v{i}"
        nodes.append(helper.make_node("AxQuantizedConv", [ports[-1].name,f"w{i%2}"], [name],
                                     name=f"conv{i}", ksize=[kh,kw], stride=[1,1], dilation=[1,1],
                                     padding=[ph,ph,pw,pw], group=1, layout="NHWC", input_dtype="U8",
                                     input_scales=[1.0], input_zeropoints=[128], weight_dtype="S8",
                                     weight_scales=[1.0]*n, output_dtype="U8", output_scales=[1.0],
                                     output_zeropoints=[128], quant_method=0))
        ports.append(helper.make_tensor_value_info(name, TensorProto.UINT8, [1,h,w,n]))
        padded = np.pad(ref, ((0,0),(ph,ph),(pw,pw),(0,0)))
        weight = weights[i%2].astype(np.int32)
        sums = np.zeros((1,h,w,n),np.int32)
        for a in range(kh):
            for b in range(kw):
                sums += padded[:,a:a+h,b:b+w,:] @ weight[:,:,a,b].T
        ref = np.clip(sums, -128, 127)
    assert ref.min() < ref.max()
    graph = helper.make_graph(nodes, "ax-model", [ports[0]], [ports[-1]], initial, value_info=ports)
    model = helper.make_model(graph, producer_name="Pulsar2", ir_version=6,
                              opset_imports=[helper.make_opsetid("",11)])
    onnx.save(model, folder/"model.onnx")
    cfg = dict(model_type="QuantAxModel", target_hardware="AX620E", npu_mode="NPU2",
               compiler=dict(npu_perf=True))
    (folder/"config.json").write_text(json.dumps(cfg))
    (x.astype(np.int16)+128).astype(np.uint8).tofile(folder/"input/x.bin")
    (ref+128).astype(np.uint8).tofile(folder/"reference.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--split-controls", action="store_true", help="Probe the onset of split-K in a separate run")
    controls.add_argument("--kernel-controls", action="store_true", help="Extend the 3x3 local-width sweep")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    metadata, board = {}, []
    selected = split_controls() if args.split_controls else kernel_controls() if args.kernel_controls else groups()
    for family, cases in selected:
        names = [case_id(*case) for case in cases]
        board.append(f"{family} {' '.join(names)}")
        for name, case in zip(names, cases):
            if name not in metadata:
                build(args.root/name, *case)
                metadata[name] = dict(case=name, **dict(zip(("h","w","k","n","kh","kw","depth"),case)))
    write_csv(args.root/"manifest.csv", list(metadata.values()))
    (args.root/"groups.txt").write_text("\n".join(board)+"\n")
