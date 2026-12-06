"""Summarize ordinary ONNX/PTQ fusion controls separately from QuantAxModel."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


def read(p):return list(csv.DictReader(p.read_text().splitlines()))


def analyze(root,out,label):
    timings={}
    if (root/"latency.csv").is_file():
        states=(root/"board_state.txt").read_text().splitlines()
        assert states.count("800000000")==states.count("disable")==3
        for r in read(root/"latency.csv"):
            timings.setdefault(r["case"],[]).append(tuple(int(r[k]) for k in ("seed","round","repeat","ns")))
    expected=[(s,t,i) for s in (630,631) for t in range(24) for i in range(5)]
    rows=[]
    for d in sorted(root.glob("h*_d1")):
        p=d/"build/compiler/debug/subgraph_npu_0/b1"
        a=[e for e in json.loads((p/"trace.json").read_text())["traceEvents"] if e.get("pid")=="npu-unchunked" and e.get("ph")=="X"]
        prof=read(p/"op_profile.csv")
        hw=json.loads((d/"build/build_context.json").read_text())["subgraphs"][0]["npu_graph_info"]
        zps=sorted({int(m.group(1)) for x in prof if x["type"]=="AxQuantizedConv"
                    if (m:=re.search(r"'r_zeropoint': array\((-?\d+)",x["attrs"]))})
        rows.append(dict(case=d.name,conv_jobs=sum(e["tid"].startswith("conv") and bool(e["args"].get("outputs")) for e in a),
                         conv_output_zero_points=";".join(map(str,zps)),
                         post_type=";".join(sorted({x["type"] for x in prof if x["type"] in ("AxClip","AxQuantizedAdd","AxQuantizedSilu","AxRelu")})),
                         has_clip=any(x["type"]=="AxClip" for x in prof),
                         has_TENG_post_task=any(e["tid"]=="teng0" and any(k in e["name"] for k in ("postop","AxQuantizedAdd","AxQuantizedSilu")) for e in a),
                         ddr_read=hw["ddr_read_bytes"],ddr_write=hw["ddr_write_bytes"],swap=hw["swap_bytes"],
                         p50_us="",p95_us="",max_rel_l2="",samples=0))
        if d.name in timings:
            a=np.array(sorted(timings[d.name]));assert list(map(tuple,a[:,:3]))==expected
            rel=[]
            for ref,output in (("input_reference.bin","y.bin"),("check_reference.bin","check_y.bin")):
                y=np.fromfile(d/output,np.float32);z=np.fromfile(d/ref,np.float32)
                assert np.isfinite(y).all() and y.size==z.size
                rel.append(np.linalg.norm(y-z)/np.linalg.norm(z))
            rows[-1].update(p50_us=np.median(a[:,-1])/1000,p95_us=np.percentile(a[:,-1],95)/1000,max_rel_l2=max(rel),samples=len(a))
        elif timings:
            assert d.name in (root/"failed_cases.txt").read_text().splitlines()
    with (out/f"{label}.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("small",type=Path);p.add_argument("large",type=Path)
    a=p.parse_args();analyze(a.small,a.out,"frontend_small");analyze(a.large,a.out,"frontend_large")
