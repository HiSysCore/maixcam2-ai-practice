"""Verify board outputs, compare paired depths, and summarize spatial tiling."""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save(path, rows):
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def summarize(root, out):
    out.mkdir(parents=True, exist_ok=True)
    raw = np.concatenate([np.genfromtxt(root/f, names=True, delimiter=",", dtype=None, encoding="utf-8")
                          for f in ("latency.csv", "height.csv")])
    checks = {}
    for name in sorted(set(raw["case"])):
        c,h,w,d = map(int,re.fullmatch(r"c(\d+)_h(\d+)_w(\d+)_d(\d+)",name).groups())
        p = root / name
        ref = (p/"reference.bin").read_bytes()
        assert (p/"y.bin").read_bytes() == ref and len(ref) == h*w*c, name
        debug = p/"build/compiler/debug/subgraph_npu_0/b1"
        with (debug/"op_profile.csv").open() as f:
            conv_ops = [r["op"] for r in csv.DictReader(f) if r["type"] == "AxQuantizedConv"]
        assert {int(re.match(r"conv(\d+)", op)[1]) for op in conv_ops} == set(range(d)), name
        trace = json.loads((debug/"trace.json").read_text())["traceEvents"]
        compute = [e for e in trace if e["pid"]=="npu-unchunked" and e["ph"]=="X"
                   and e["tid"] in ("conv0","conv1") and e["args"].get("outputs")]
        with (p/"launches.csv").open() as f:
            launches = list(csv.DictReader(f))
        assert len(compute) == len(launches), name
        # Read outstanding external traffic from the compiler's assembled DDR report.
        log = (p/"build.log").read_text()
        rw = {key:int(value.replace(",","")) for key,value in re.findall(r"│ ([RW])\s*│ DDR\s*│\s*([\d,]+)\s*│", log)}
        tiles = sorted({(int(l["tile_h"]), int(l["tile_w"]), int(l["icb"]), int(l["ocb"])) for l in launches})
        checks[name] = dict(model=name, c=c, h=h, w=w, depth=d, starts=len(launches),
                            tile_h_w_icb_ocb=" ".join("x".join(map(str,t)) for t in tiles),
                            conv0_starts=sum(l["lane"]=="conv0" for l in launches),
                            conv1_starts=sum(l["lane"]=="conv1" for l in launches),
                            trace_lane_us=sum(e["dur"] for e in compute),
                            ddr_r=rw["R"],ddr_w=rw["W"],byte_exact=True)
    save(out/"models.csv", list(checks.values()))
    results, costs = [], {}
    for label in sorted(set(raw["family"])):
        subset=raw[raw["family"]==label]
        for base in sorted({name.rsplit("_",1)[0] for name in subset["case"]}):
            values=[]
            for depth in (2,18):
                name=base+f"_d{depth}"
                z=np.sort(subset[subset["case"]==name],order=["seed","round","repeat"])
                seeds=(630,631) if label=="height" else (620,621)
                expected=np.array([(s,r,j) for s in seeds for r in range(24) for j in range(5)])
                np.testing.assert_array_equal(np.column_stack([z[k] for k in ("seed","round","repeat")]),expected)
                assert np.all(z["ns"]>0)
                values.append(np.median(z["ns"].reshape(2,24,5),axis=2)/1000)
            diff=values[1]-values[0]
            dm=np.median(diff)
            c,h,w=map(int,re.fullmatch(r"c(\d+)_h(\d+)_w(\d+)",base).groups())
            costs[label,c,h,w]=diff
            low,high = (checks[base+f"_d{n}"] for n in (2,18))
            results.append(dict(family=label,c=c,h=h,w=w,positions=h*w,short_us=np.median(values[0]),
                                long_us=np.median(values[1]),delta_us=dm,extra_macs=16*h*w*c*c,
                                effective_mac_per_cycle=16*h*w*c*c/(800*dm),run_a_us=np.median(diff[0]),
                                run_b_us=np.median(diff[1]),ddr_r_delta=high["ddr_r"]-low["ddr_r"],
                                ddr_w_delta=high["ddr_w"]-low["ddr_w"]))
    save(out/"timing.csv",results)
    rng=np.random.default_rng(620)
    ix=rng.integers(0,24,(5000,2,24))
    boundaries=[]
    for h in (16,32,64,128):
        for a,b in ((15,16),(16,17),(17,18)):
            delta=costs["height",32,h,b]-costs["height",32,h,a]
            lo,hi=np.quantile(np.median(delta[np.arange(2)[None,:,None],ix],axis=(1,2)),[.025,.975])
            boundaries.append(dict(height=h,width_before=a,width_after=b,paired_delta_us=np.median(delta),
                                   lo95_us=lo,hi95_us=hi))
    save(out/"boundaries.csv",boundaries)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.3),layout="constrained")
    for h in (16,32,64,128):
        rs=sorted((r for r in results if r["family"]=="height" and r["h"]==h),key=lambda r:r["w"])
        axes[0].plot([r["w"] for r in rs],[r["delta_us"] for r in rs],"o-",label=f"H={h}")
    axes[0].set(xlabel="Output width",xticks=[15,16,17,18],ylabel="18 layers minus 2 (µs)",title="Width boundary at fixed channels (32)")
    axes[0].legend()
    rs=sorted((r for r in results if r["family"]=="aspect"),key=lambda r:r["h"])
    axes[1].plot(range(len(rs)),[r["delta_us"] for r in rs],"o-",color="#986348")
    axes[1].set(xticks=range(len(rs)),xticklabels=[f'{r["h"]}×{r["w"]}' for r in rs],xlabel="H × W",
                title="Same 256 positions and MAC count",ylabel="18 layers minus 2 (µs)")
    axes[1].tick_params(axis="x",rotation=45)
    for a in axes:a.grid(axis="y",alpha=.25)
    fig.savefig(out/"spatial.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    summarize(args.root,args.out)
