"""Summarize matched board runs, decoded channel blocks, and CONV task times."""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CHANNELS = [8, 15, 16, 17, 31, 32, 33, 63, 64, 65]
SIDE = 64


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def key(ci, co):
    return f"i{ci:02d}_o{co:02d}"


def analyze(root, out):
    out.mkdir(exist_ok=True, parents=True)
    def timing(name):
        return np.genfromtxt(root / name, names=True, delimiter=",", dtype=None, encoding="utf-8")
    raw = timing("latency.csv")
    controls = timing("controls.csv")
    assert len(raw) == 48000 and (raw["ns"] > 0).all()
    matched, metrics = {}, {}
    main = []
    for name in sorted(set(raw["case"]) | set(controls["case"])):
        ci, co = map(int, re.fullmatch(r"i(\d+)_o(\d+)", name).groups())
        d = root / name
        y = (d / "y.bin").read_bytes()
        assert len(y) == SIDE**2 * co and y == (d / "reference.bin").read_bytes(), name
        regs = list(csv.DictReader((d / "launches.csv").open()))
        icb = {int(r["icb"]) for r in regs}
        assert len(icb) == 1
        ib = icb.pop()
        ob = sum(int(r["pixels"]) * int(r["ocb"]) for r in regs) / SIDE**2
        assert ib == (ci+15)//16 and ob.is_integer() and ob >= (co+7)//8, (ci, co, ib, ob)
        assert all(int(r["act_bits_mode"]) == int(r["weight_bits_mode"]) == 2 for r in regs)
        trace = json.loads((d/"build/compiler/debug/subgraph_npu_0/b1/trace.json").read_text())
        events = [e for e in trace["traceEvents"] if e["ph"] == "X" and e["pid"] == "npu-unchunked"]
        compute = [e for e in events if e["tid"] in ("conv0", "conv1") and e["args"].get("outputs")]
        assert len(compute) == len(regs), name
        lanes = {e["tid"] for e in compute}
        assert lanes <= {"conv0", "conv1"}
        m = dict(cin=ci, cout=co, in_blocks=ib, pixel_weighted_out_blocks=int(ob),
                 cin_slots=ib*16, cout_slots=int(ob)*8, channel_slot_waste_pct=100*(1-ci*co/(ib*16*ob*8)),
                 starts=len(regs), trace_conv_lane_us=sum(e["dur"] for e in compute),
                 trace_sdma_us=sum(e["dur"] for e in events if e["tid"]=="sdma0"))
        metrics[ci, co] = m
        if ci not in CHANNELS or co not in CHANNELS:
            continue
        subset = np.sort(raw[raw["case"] == name], order=["seed", "round", "repeat"])
        ix = np.array([(s,r,j) for s in (620,621,622,623) for r in range(24) for j in range(5)])
        np.testing.assert_array_equal(np.column_stack([subset[k] for k in ("seed","round","repeat")]), ix)
        times = subset["ns"] / 1000
        matched[ci, co] = np.median(times.reshape(4,24,5), axis=2)
        main.append(dict(**m, runs=len(times), board_p50_us=np.median(times), board_p95_us=np.percentile(times,95)))
    save(out/"grid.csv", main)
    save(out/"all_blocks.csv", list(metrics.values()))

    rng = np.random.default_rng(630)
    indices = rng.integers(0,24,(5000,2,24))
    contrasts = []
    for axis in ("Cin","Cout"):
        for other in CHANNELS:
            for before, after in zip(CHANNELS,CHANNELS[1:]):
                if axis=="Cin":
                    a,b=(before,other),(after,other)
                    indices_seed=slice(2,4)
                else:
                    a,b=(other,before),(other,after)
                    indices_seed=slice(0,2)
                diff = (matched[b]-matched[a])[indices_seed]
                boot=np.median(diff[np.arange(2)[None,:,None],indices],axis=(1,2))
                lo,hi=np.quantile(boot,[.025,.975])
                contrasts.append(dict(vary=axis,other_channels=other,before=before,after=after,
                                      paired_delta_us=np.median(diff),lo95_us=lo,hi95_us=hi,
                                      trace_lane_delta_us=metrics[b]["trace_conv_lane_us"]-metrics[a]["trace_conv_lane_us"]))
    save(out/"adjacent.csv", contrasts)
    slices=[]
    for axis in ("Cin", "Cout"):
        mask = controls["seed"] >= 632 if axis == "Cin" else controls["seed"] < 632
        selected=controls[mask]
        for n in sorted({int(s[1:3]) if axis=="Cin" else int(s[-2:]) for s in selected["case"]}):
            ci,co = (n,64) if axis=="Cin" else (64,n)
            t = selected[selected["case"]==key(ci,co)]["ns"]/1000
            assert len(t) == (480 if n==32 else 240) and np.all(t>0)
            slices.append(dict(vary=axis, channels=n, runs=len(t), **metrics[ci,co],
                               board_p50_us=np.median(t),board_p95_us=np.percentile(t,95)))
    save(out/"slices.csv",slices)
    fig, axes=plt.subplots(1,3,figsize=(15,5),layout="constrained")
    for ax,field,title,fmt in zip(axes,("board_p50_us","trace_conv_lane_us","channel_slot_waste_pct"),
                                    ("Board latency, P50 (µs)","Estimated CONV work (lane·µs)","Unused encoded channel slots (%)"),
                                    (".0f",".1f",".0f")):
        grid=np.array([r[field] for r in main]).reshape(10,10)
        im=ax.imshow(grid,cmap="viridis",origin="lower")
        for i in range(10):
            for j in range(10):
                ax.text(j,i,format(grid[i,j],fmt),fontsize=7,ha="center",va="center",
                        color="black" if im.norm(grid[i,j])>.6 else "white")
        ax.set(xticks=range(10),xticklabels=CHANNELS,yticks=range(10),yticklabels=CHANNELS,
               xlabel="Output channels",ylabel="Input channels",title=title)
    fig.savefig(out/"grid.png",dpi=175)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,6.4),sharex=True,layout="constrained")
    for j,axis in enumerate(("Cin","Cout")):
        pts=[x for x in slices if x["vary"]==axis]
        ns=[x["channels"] for x in pts]
        for ax,field,label,color in zip(axes[:,j],("board_p50_us","trace_conv_lane_us"),
                                      ("Board P50 (µs)","CONV work (lane·µs)"),("#176478","#a64b27")):
            ax.plot(ns,[x[field] for x in pts],".-",color=color)
            for n in (16,32,48,64): ax.axvline(n,color="grey",lw=.7,ls=":")
            ax.grid(axis="y",alpha=.25)
            ax.set_ylabel(label)
        axes[0,j].set_title("Sweep "+axis+", other dimension = 64")
        axes[1,j].set_xlabel(axis)
    fig.savefig(out/"slices.png",dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    analyze(args.root,args.out)
