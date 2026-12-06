"""Probe whether 4-bit weights remain packed with 16-bit Conv activations."""
import argparse
import csv
import gzip
import importlib.util
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as NH


TYPES = {"FP16": (T.FLOAT16, np.float16), "BF16": (T.BFLOAT16, ml_dtypes.bfloat16),
         "S16": (T.INT16, np.int16), "U16": (T.UINT16, np.uint16),
         "S4": (T.INT4, ml_dtypes.int4), "S8": (T.INT8, np.int8)}


def build(root, act, weight, h=4, w=16, c=32, depth=1):
    p = root/f"h{h}_w{w}_c{c}_{act.lower()}_{weight.lower()}_d{depth}"
    p.mkdir(parents=True, exist_ok=True)
    floating = act in ("FP16", "BF16")
    rng = np.random.default_rng(620)
    shape = (1,h,w,c)
    codes, scales = [], []
    if depth == 1 or floating:
        for _ in range(min(2,depth)):
            codes.append(rng.choice([-8,-7,-5,-3,-1,1,2,4,6,7],(c,c)).astype(np.int32))
            scales.append(np.resize(np.array([0.0625,0.125,0.25,0.5],np.float32),c) if floating else np.ones(c,np.float32))
            if depth > 1:
                scales[-1] /= 8  # Keep the floating chain well-conditioned.
    else:
        # Dense transforms whose product only permutes channels. Exact integer
        # reference, uses positive/negative weights, and avoids chain overflow.
        had = np.ones((1,1),np.int32)
        while len(had)<c:
            had = np.block([[had,had],[had,-had]])
        assert len(had)==c
        a = had*rng.choice([-1,1],c).astype(np.int32)
        b = a.T[rng.permutation(c)]
        codes, scales = [a,b],[np.ones(c,np.float32),np.full(c,1/c,np.float32)]
    want_w = [code * scale[:,None] for code,scale in zip(codes,scales)]
    carrier = want_w if weight==act else codes
    initializers = [NH.from_array(v.astype(TYPES[weight][1]).reshape(c,c,1,1),f"w{i}") for i,v in enumerate(carrier)]
    nodes, info = [], []
    x_name = "x"
    for i in range(depth):
        y_name = "y" if i+1==depth else f"v{i}"
        args = dict(ksize=[1,1],stride=[1,1],dilation=[1,1],padding=[0,0,0,0],group=1,layout="NHWC",
                    output_dtype=act,quant_method=0)
        if floating:
            args.update(weight_scales=(np.ones(c) if weight==act else scales[i%2]).tolist(),weight_scales2=[1.0]*c)
        else:
            zero = 32768 if act=="U16" else 0
            args.update(weight_dtype=weight,input_dtype=act,input_scales=[1.0],input_zeropoints=[zero],
                        weight_scales=scales[i%2].tolist(),output_scales=[1.0],output_zeropoints=[zero])
        nodes.append(H.make_node("AxConv" if floating else "AxQuantizedConv",[x_name,f"w{i%2}"],
                                 [y_name],name=f"conv{i}",**args))
        info.append(H.make_tensor_value_info(y_name,TYPES[act][0],shape))
        x_name = y_name
    graph = H.make_graph(nodes,"ax-model",[H.make_tensor_value_info("x",TYPES[act][0],shape)],
                         info[-1:],initializers,value_info=info[:-1])
    onnx.save(H.make_model(graph,producer_name="Pulsar2",ir_version=9,opset_imports=[H.make_opsetid("",11)]),p/"model.onnx")
    (p/"config.json").write_text(json.dumps(dict(model_type="QuantAxModel",target_hardware="AX620E",npu_mode="NPU2",
                                                 compiler=dict(npu_perf=True))))
    write_samples(p,rng,act,want_w,shape,depth)


def write_samples(p,rng,act,want_w,shape,depth):
    floating = act in ("FP16","BF16")
    for name in ("input","check"):
        (p/name).mkdir(exist_ok=True)
        limit = 2000 if depth==1 or floating else 64
        x = rng.integers(-limit,limit+1,shape,dtype=np.int32)
        zero = 32768 if act == "U16" else 0
        x = (x.astype(np.float32)/512).astype(TYPES[act][1]).astype(np.float32) if floating else x
        y = x.copy()
        for i in range(depth):
            y = y @ want_w[i%2].T + zero
            if not floating:
                limits = np.iinfo(TYPES[act][1])
                y = np.clip(np.rint(y),limits.min,limits.max)
            y = y.astype(TYPES[act][1]).astype(np.float32)-zero
        (x+zero).astype(TYPES[act][1]).tofile(p/name/"x.bin")
        np.save(p/f"{name}_reference.npy",(y+zero).astype(TYPES[act][1]).astype(np.float64))


def init_decoder():
    decoder = Path(__file__).resolve().parents[1]/"conv_mac"
    sys.path.insert(0,str(decoder))
    spec = importlib.util.spec_from_file_location("conv_mac_audit",decoder/"audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def audit_case(p):
    mod = init_decoder()
    h,w,c,act,weight,depth = p.name.split("_")
    h,w,c,depth = [int(s[1:]) for s in (h,w,c,depth)]
    act, weight = act.upper(), weight.upper()
    q = p/mod.DEBUG_VIEW
    trace = json.loads((q/"trace.json").read_text())["traceEvents"]
    tasks = [e for e in trace if e.get("ph")=="X" and e.get("pid")=="npu-unchunked"
             and e["tid"] in ("conv0","conv1","teng0") and e["args"].get("outputs")]
    teng_weights = {w for t in tasks if t["tid"]=="teng0" for w in re.findall(r"\(1, 1, 1, \d+, \d+\)_(\w+)_\d+",t["args"]["inputs"])}
    layers = {int(m.group(1)) for e in tasks if (m:=re.match(r"^conv(\d+)(?:_|$)",e["name"]))}
    assert layers == set(range(depth)), p
    row = dict(case=p.name,act=act,model_weight=weight,h=h,w=w,c=c,depth=depth,
               macs=h*w*c*c*depth,trace_lanes=";".join(sorted({e["tid"] for e in tasks})),
               teng_weight_buffers=";".join(sorted(teng_weights)),act_modes="",weight_modes="",conv_starts="",
               trace_conv_lane_cycles=round(800*sum(e["dur"] for e in tasks if e["tid"].startswith("conv"))),
               max_abs="",relative_l2="",status="",board_match="")
    config = json.loads((p/"build/build_context.json").read_text())
    hw = config["subgraphs"][0]["npu_graph_info"]
    row.update({k:hw[k] for k in ("ddr_read_bytes","ddr_write_bytes","swap_bytes","param_bytes")})
    outputs = [("input","y.bin"),("check","check_y.bin")]
    cache = [p/"dispatch.log.gz",*(p/f"sim_{n}" for _,n in outputs)]
    sources = [p/"build/compiled.axmodel",*(p/name/"x.bin" for name,_ in outputs)]
    cached = all(f.is_file() for f in cache) and min(f.stat().st_mtime_ns for f in cache) >= max(f.stat().st_mtime_ns for f in sources)
    if cached:
        with gzip.open(cache[0],"rt") as f:
            log = f.read()
        raw = [f.read_bytes() for f in cache[1:]]
    else:
        try:
            a, log = mod.replay(p)
            b, _ = mod.replay(p,"check")
        except Exception as e:
            row["status"] = "replay_failed"
            (p/"replay_error.txt").write_text(str(e))
            print(p.name,str(e).splitlines()[0],flush=True)
            return row
        raw = [a.tobytes(),b.tobytes()]
        with gzip.open(cache[0],"wt") as f:
            f.write(log)
    regs = [x for x in mod.conv_records(p,log) if x["compute"]]
    assert len(regs) == sum(e["tid"].startswith("conv") for e in tasks), p
    if regs:
        for name in ("act","weight"):
            row[f"{name}_modes"] = ";".join(map(str,sorted({r[f"{name}_mode"] for r in regs})))
        assert all(r["act_mode"]==3 and r["weight_mode"]=={"S4":1,"S8":2}[weight]
                   and r["act_signed"]==int(act=="S16") and r["weight_signed"]==1 for r in regs), p
    else:
        assert act in ("FP16","BF16") and teng_weights=={"FP32"}, p
    row["conv_starts"] = len(regs)
    errs, matches = [], []
    assert raw[0]!=raw[1], p
    for buf, (name, board_name) in zip(raw,outputs):
        report = np.load(p/f"{name}_reference.npy").reshape(-1)
        vals = np.frombuffer(buf,dtype=TYPES[act][1]).astype(np.float64)
        assert np.isfinite(vals).all(), p
        err = vals-report
        errs.append((float(np.abs(err).max()),float(np.linalg.norm(err)/np.linalg.norm(report))))
        if not cached:
            (p/f"sim_{board_name}").write_bytes(buf)
        if (p/board_name).exists():
            matches.append(buf == (p/board_name).read_bytes())
    row.update(max_abs=max(e[0] for e in errs),relative_l2=max(e[1] for e in errs))
    ok = row["relative_l2"]<0.065 if act in ("FP16","BF16") else row["max_abs"] == 0
    row["status"] = "verified" if ok else "reference_mismatch"
    if matches:
        assert len(matches)==2 and all(matches), p
        row["board_match"] = "yes"
    print(row,flush=True)
    return row


def audit(root, jobs):
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(audit_case,sorted(root.glob("h*_d*"))))
    groups = {}
    for row in rows:
        if row["status"]=="verified":
            groups.setdefault(row["case"].rsplit("_d",1)[0],[]).append((int(row["depth"]),row["case"]))
    with (root/"summary.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root/"groups.txt").write_text("\n".join(
        f"{g} {' '.join(n for _,n in sorted(names))}" for g,names in groups.items())+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--audit",action="store_true")
    ap.add_argument("--sweep",action="store_true")
    ap.add_argument("--jobs",type=int,default=4)
    ns = ap.parse_args()
    if ns.audit:
        audit(ns.root,ns.jobs)
    else:
        for a in ("FP16","BF16","S16","U16"):
            for w in ("S4", a if a in ("FP16","BF16") else "S8"):
                if not ns.sweep:
                    build(ns.root,a,w)
                    continue
                shapes = ((8,64,64),) if a in ("FP16","BF16") else ((8,64,64),(16,256,32),(16,256,64),(16,256,128))
                for h, width, c in shapes:
                    for d in (2,10,18):
                        build(ns.root,a,w,h,width,c,d)
