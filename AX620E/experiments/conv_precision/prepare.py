"""Prepare typed, dense 1x1 Conv probes and fixed-interface chains."""
import argparse
import csv
import json
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


TYPES = {
    "S4": (TensorProto.INT4, ml_dtypes.int4, -8, 7, 0),
    "U4": (TensorProto.UINT4, ml_dtypes.uint4, 0, 15, 8),
    "S8": (TensorProto.INT8, np.int8, -128, 127, 0),
    "U8": (TensorProto.UINT8, np.uint8, 0, 255, 128),
    "BF16": (TensorProto.BFLOAT16, ml_dtypes.bfloat16, None, None, 0),
    "FP32": (TensorProto.FLOAT, np.float32, None, None, 0),
}
# Label, activation, weights, output, ONNX weight carrier.
MODES = {
    "s8_s8": ("S8", "S8", "S8", "S8"),
    "u8_s8": ("U8", "S8", "U8", "S8"),
    "u8_u8": ("U8", "U8", "U8", "U8"),
    "u8_u8_high": ("U8", "U8", "U8", "U8"),
    "s4_s4": ("S4", "S4", "S4", "S4"),
    "u4_s4": ("U4", "S4", "U4", "S4"),
    "s4_s4_carrier8": ("S4", "S4", "S4", "S8"),
    "u4_s4_out8": ("U4", "S4", "U8", "S4"),
    "s4_s4_out8": ("S4", "S4", "S8", "S4"),
    "s4_s4_cast": ("S4", "S4", "S4", "S4"),
    "u4_s4_cast": ("U4", "S4", "U4", "S4"),
    "s8_s4": ("S8", "S4", "S8", "S4"),
    "u8_s4": ("U8", "S4", "U8", "S4"),
    "u8_s4_carrier8": ("U8", "S4", "U8", "S8"),
    "bf16": ("BF16", "BF16", "BF16", "BF16"),
    "fp32": ("FP32", "FP32", "FP32", "FP32"),
}


def encode(t, a):
    if t in ("S4", "U4"):
        assert a.size % 2 == 0
        n = a.reshape(-1).astype(np.uint8) & 15
        return (n[::2] | (n[1::2] << 4)).tobytes()
    return a.astype(TYPES[t][1]).tobytes()


def port(name, t, h, w, c):
    return helper.make_tensor_value_info(name, TYPES[t][0], [1,h,w,c])


def build(folder, mode, h, w, c, depth):
    a, wt, y, carrier = MODES[mode]
    f = a in ("BF16", "FP32")
    wrap = mode.endswith("_cast")
    io = ("S8" if a == "S4" else "U8") if wrap else a
    assert depth == 1 or a == y
    weights = []
    scale = 1.0
    for seed in (701,702)[:min(depth,2)]:
        rng = np.random.default_rng(seed)
        if mode == "u8_u8_high":
            z = rng.integers(129,244,(c,c),dtype=np.int32)
            scale = 1/(128*c)
        elif wt == "U8":
            # Positive dense weights; normalized output remains informative.
            z = rng.integers(1,4,(c,c),dtype=np.int32)
            scale = 1/(2*c)
        else:
            z = rng.choice([-1,1],(c,c)).astype(np.int32)
            if f:
                z = z.astype(np.float32) / (2**((c.bit_length()-1)//2))
        weights.append(z)
    initial = [numpy_helper.from_array(z.reshape(c,c,1,1).astype(TYPES[carrier][1]), f"w{i}")
               for i,z in enumerate(weights)]
    nodes, values = [], []
    prev = "x"
    if wrap:
        prev = "x_cast"
        nodes.append(helper.make_node("AxCast", ["x"], [prev], name="cast_in", to=a))
        values.append(port(prev,a,h,w,c))
    for i in range(depth):
        out = "y" if i == depth-1 and not wrap else f"v{i}"
        opts = dict(stride=[1,1], padding=[0,0,0,0], dilation=[1,1], group=1,
                    layout="NHWC", output_dtype=y, quant_method=0)
        if not f:
            opts.update(ksize=[1,1], input_dtype=a, input_scales=[1.0], input_zeropoints=[TYPES[a][4]],
                        weight_dtype=wt, weight_scales=[scale]*c, output_scales=[1.0],
                        output_zeropoints=[TYPES[y][4]])
        else:
            opts.update(ksize=[1,1], weight_scales=[1.0]*c, weight_scales2=[1.0]*c)
        nodes.append(helper.make_node("AxConv" if f else "AxQuantizedConv", [prev,f"w{i%2}"], [out],
                                      name=f"conv{i}", **opts))
        values.append(port(out,y,h,w,c))
        prev = out
    if wrap:
        nodes.append(helper.make_node("AxCast", [prev], ["y"], name="cast_out", to=io))
        values.append(port("y",io,h,w,c))
    graph = helper.make_graph(nodes,"ax-model",[port("x",io,h,w,c)],[values[-1]],initial,value_info=values[:-1])
    model = helper.make_model(graph,producer_name="Pulsar2",ir_version=9 if a in ("S4","U4") or wt=="S4" else 6,
                              opset_imports=[helper.make_opsetid("",11)])
    folder.mkdir(parents=True,exist_ok=True)
    onnx.save(model,folder/"model.onnx")
    config = dict(model_type="QuantAxModel",target_hardware="AX620E",npu_mode="NPU2",compiler=dict(npu_perf=True))
    (folder/"config.json").write_text(json.dumps(config))
    for input_folder, ref_file, seed in (("input","reference.npy",623),("check","check_reference.npy",624)):
        rng = np.random.default_rng(seed)
        x = rng.integers(-3,4,(1,h,w,c),dtype=np.int32)
        if wt == "U8":
            x += rng.integers(-32,33,(1,h,w,1),dtype=np.int32)
        if f:
            x = x.astype(np.float32)/8
        ref = x.copy()
        for i in range(depth):
            ref = ref @ weights[i%2].T
            if not f:
                lo,hi,z = TYPES[y][2:]
                ref = np.clip(np.rint(ref*scale)+z,lo,hi).astype(np.int32)-z
            elif y == "BF16":
                ref = ref.astype(ml_dtypes.bfloat16).astype(np.float32)
        (folder/input_folder).mkdir(exist_ok=True)
        (folder/input_folder/"x.bin").write_bytes(encode(io,x+TYPES[a][4]))
        np.save(folder/ref_file,ref+TYPES[y][4])


def main(root, sweep, modes, common=False):
    root.mkdir(parents=True,exist_ok=True)
    rows,groups = [],[]
    for mode in modes:
        full = ((16,256,32),(16,256,64),(16,128,128),(8,128,32),(16,256,128),(16,512,64))
        floating = ((4,16,32),(8,64,32),(8,64,64))
        if common:
            shapes = ((8,64,64),)
        elif sweep:
            shapes = floating if mode in ("fp32","bf16") else full
        else:
            shapes = ((4,16,32),)
        for h,w,c in shapes:
            names = []
            for d in ((2,10,18) if sweep else (1,)):
                a,wt,y,carrier = MODES[mode]
                if d>1 and a!=y:
                    continue
                name = f"h{h}_w{w}_c{c}_{mode}_d{d}"
                build(root/name,mode,h,w,c,d)
                names.append(name)
                io = ("S8" if a=="S4" else "U8") if mode.endswith("_cast") else y
                rows.append(dict(case=name,mode=mode,act=a,weight=wt,output=y,io_output=io,carrier=carrier,h=h,w=w,c=c,depth=d))
            if names:
                groups.append(f"h{h}_w{w}_c{c}_{mode} {' '.join(names)}")
    with (root/"manifest.csv").open("w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root/"groups.txt").write_text("\n".join(groups)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--sweep",action="store_true")
    parser.add_argument("--common",action="store_true",help="Measure only the common 512×64×64 MatMul shape")
    parser.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    args = parser.parse_args()
    main(args.root,args.sweep or args.common,args.modes,args.common)
