"""Validate board results and compare measured time with decoded CONV work."""
import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FREQ_MHZ = 800
SEEDS = (630, 631)
DEBUG_VIEW = "build/compiler/debug/subgraph_npu_0/b1"


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def intervals(events):
    merged = []
    for lo, hi in sorted((x["ts"],x["ts"]+x["dur"]) for x in events):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(hi,merged[-1][1])
        else:
            merged.append([lo,hi])
    return sum(hi-lo for lo,hi in merged)


def inspect_model(case, meta):
    y = (case/"y.bin").read_bytes()
    assert len(y) == meta["h"]*meta["w"]*meta["n"] and y == (case/"reference.bin").read_bytes(), case
    context = json.loads((case/"build/build_context.json").read_text())
    subgraph, = context["subgraphs"]
    assert subgraph["type"] == "NPU"
    expected_macs = math.prod(meta.values())
    assert context["macs"] == subgraph["macs"] == expected_macs, case
    hardware = subgraph["npu_graph_info"]
    trace = json.loads((case/DEBUG_VIEW/"trace.json").read_text())["traceEvents"]
    trace = [e for e in trace if e.get("ph")=="X" and e.get("pid")=="npu-unchunked"]
    conv = [e for e in trace if e["tid"] in ("conv0","conv1") and e["args"].get("outputs")]
    layers = {int(m.group(1)) for e in conv if (m := re.match(r"^conv(\d+)(?:_|$)",e["name"]))}
    assert layers == set(range(meta["depth"])), case
    sdma = [e for e in trace if e["tid"].startswith("sdma")]
    configs = [{k:int(v) for k,v in r.items() if k not in ("case","lane","other_fields")}
               | {"lane":r["lane"]} for r in read_csv(case/"launches.csv")]
    jobs = [r for r in configs if r["compute"]]
    assert len(jobs) == len(conv) > 0 and all(r["sparsity_en"] == 0 for r in jobs), case
    weights = [r for r in configs if r["load"] and r["weight_enable"]]
    partials = [r for r in jobs if r["rdma1"]]
    timings = Counter(round(e["dur"]*FREQ_MHZ) for e in conv)
    tile_fields = ("h","w","icb","ocb","kh","kw","mac_16p4oc_mode","small_ic_opt","small_oc_mode","small_pixel_mode")
    tiles = Counter(tuple(r[k] for k in tile_fields) for r in jobs)
    # Candidate 1x1 work term, not a hardware readout. Per launch we
    # add one fitted startup constant from the aligned central 1x1 tile.
    pred = (sum(63 + 8*r["h"]*((r["w"]+7)//8)*((r["icb"]+1)//2)*((r["ocb"]+3)//4) for r in jobs)
            if meta["kh"] == meta["kw"] == 1 else None)
    total_cycles = sum(n*t for t,n in timings.items())
    s32_tiles = [r for r in jobs if r["ofm_mode"] == 3]
    final = [r for r in jobs if r["ofm_mode"] == 1]
    assert final, case
    counts = Counter(r["lane"] for r in jobs)
    return dict(**meta, macs=expected_macs, conv0=counts["conv0"], conv1=counts["conv1"],
                cycles_by_job=";".join(f"{t}:{n}" for t,n in sorted(timings.items())),
                tiles_h_w_icb_ocb_kh_kw_flags=";".join("x".join(map(str,t))+f":{n}" for t,n in sorted(tiles.items())),
                weight_loads=len(weights), weight_reads_rdma2=sum(r["load_rdma2"] for r in weights),
                partial_read_jobs=len(partials), partial_read_rdma1=sum(r["rdma1"] for r in partials),
                mode3_write_jobs=len(s32_tiles), mode3_wdma=sum(r["wdma"] for r in s32_tiles),
                conv_lane_cycles=total_cycles, candidate_1x1_cycles=pred,
                candidate_1x1_error_cycles=None if pred is None else total_cycles-pred,
                trace_conv_union_us=intervals(conv), trace_sdma_union_us=intervals(sdma),
                ddr_read_bytes=hardware["ddr_read_bytes"], ddr_write_bytes=hardware["ddr_write_bytes"],
                swap_bytes=hardware["swap_bytes"], reference_match=True)


def analyze(root, out):
    out.mkdir(parents=True, exist_ok=True)
    states = (root/"board_state.txt").read_text().splitlines()
    assert states.count("800000000") == states.count("disable") == 3, states
    meta = {r["case"]:{k:int(v) for k,v in r.items() if k != "case"} for r in read_csv(root/"manifest.csv")}
    models = {name:inspect_model(root/name,m) for name,m in meta.items()}
    groups = {k:v for k,*v in (line.split() for line in (root/"groups.txt").read_text().splitlines())}
    sample = defaultdict(list)
    for r in read_csv(root/"latency.csv"):
        sample[r["family"],r["case"]].append(tuple(int(r[k]) for k in ("seed","round","repeat","ns")))
    expected = [(s,r,j) for s in SEEDS for r in range(24) for j in range(5)]
    samples = {}
    board = []
    for (family,name), raw in sample.items():
        a = np.array(sorted(raw))
        assert [tuple(r) for r in a[:,:3]] == expected and name in groups[family], (family,name)
        assert np.min(a[:,3]) > 0
        t = a[:,3]/1000
        samples[family,name] = np.median(t.reshape(len(SEEDS),24,5),axis=-1)
        board.append(dict(family=family,case=name,samples=len(t),board_p50_us=np.median(t),board_p95_us=np.percentile(t,95),**models[name]))
    assert set(samples) == {(f,n) for f,names in groups.items() for n in names}
    boot = np.random.default_rng(620).integers(0,24,(10000,len(SEEDS),24))

    def estimate(t):
        lo, hi = np.percentile(np.median(t[np.arange(len(SEEDS))[None,:,None],boot],axis=(1,2)), [2.5,97.5])
        return dict(delta_us=np.median(t),lo95_us=lo,hi95_us=hi,seed630_us=np.median(t[0]),seed631_us=np.median(t[1]))

    by_depth, edges, pairs = [], [], {}
    for family,names in groups.items():
        for a,b in zip(names,names[1:]):
            if meta[a]["depth"] == meta[b]["depth"] == 1:
                edges.append(dict(family=family,before=a,after=b,**estimate(samples[family,b]-samples[family,a])))
        depths = defaultdict(dict)
        for n in names:
            depths[n.rsplit("_d",1)[0]][meta[n]["depth"]] = n
        for key, pair in depths.items():
            if set(pair) != {2,10}:
                continue
            a,b = pair[2],pair[10]
            delta = samples[family,b]-samples[family,a]
            pairs[family,key] = delta
            ma,mb = models[a],models[b]
            macs = mb["macs"]-ma["macs"]
            by_depth.append(dict(family=family,short=a,long=b,extra_macs=macs,**estimate(delta),
                                 mac_per_cycle=macs/(np.median(delta)*FREQ_MHZ),
                                 extra_ddr_read=mb["ddr_read_bytes"]-ma["ddr_read_bytes"],
                                 extra_ddr_write=mb["ddr_write_bytes"]-ma["ddr_write_bytes"],
                                 extra_conv_lane_cycles=mb["conv_lane_cycles"]-ma["conv_lane_cycles"],
                                 extra_conv0=mb["conv0"]-ma["conv0"],extra_conv1=mb["conv1"]-ma["conv1"]))
        if family.startswith(("width_","spatial_")):
            keys = list(depths)
            for a,b in zip(keys,keys[1:]):
                edges.append(dict(family=family,before=a,after=b,**estimate(pairs[family,b]-pairs[family,a])))
    write_csv(out/"models.csv",[dict(case=k,**v) for k,v in models.items()])
    write_csv(out/"board.csv",board)
    write_csv(out/"deltas.csv",edges)
    write_csv(out/"chain.csv",by_depth)
    print(f"{len(models)} verified board outputs, {sum(len(a) for a in sample.values())} timings")
    plot(board, by_depth, out)


def plot(board, chains, out):
    fig, axes = plt.subplots(2,2,figsize=(11,7.2),layout="constrained")
    for i, axis in enumerate(("k","n")):
        for h,w,style in ((64,64,"o-"),(8,128,"s--")):
            data = sorted((r for r in board if r["family"].startswith(f"{axis}_{h}x{w}_")),key=lambda r:r[axis])
            if not data:
                continue
            x = [r[axis] for r in data]
            axes[0,i].plot(x,[r["board_p50_us"] for r in data],style,label=f"{h}×{w}")
            axes[1,i].plot(x,[r["conv_lane_cycles"] for r in data],style,label=f"{h}×{w}")
        for ax in axes[:,i]:
            ax.set_xlabel(f"{axis.upper()} (other dimension = 64)")
            ax.grid(alpha=.22)
            if ax.lines:
                ax.legend()
        axes[0,i].set_ylabel("Board P50 (µs)")
        axes[1,i].set_ylabel("Trace CONV work (lane cycles)")
    if axes[0,0].lines:
        fig.savefig(out/"channel_axes.png",dpi=170)
    plt.close(fig)
    if any(r["family"].startswith("spatial_") for r in chains):
        fig, axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
        for c,ax in zip((32,64),axes):
            data = sorted((r for r in chains if r["family"].startswith(f"spatial_c{c}_")),
                          key=lambda r:int(r["long"].split("_")[1][1:]))
            x = [int(r["long"].split("_")[1][1:]) for r in data]
            ax.plot(x,[r["delta_us"] for r in data],"o-",markersize=4)
            for edge in (8,16,24,32):
                ax.axvline(edge+.5,color="#555",alpha=.5,ls=":")
            ax.set(xlabel="Full output width W",ylabel="Board 10 − 2 layers (µs)",title=f"3×3, H=64, K=N={c}")
            ax.grid(axis="y",alpha=.22)
        fig.savefig(out/"spatial_sweep.png",dpi=170)
        plt.close(fig)
    if not any(r["family"].startswith("width_") for r in chains):
        return
    fig, axes = plt.subplots(1,2,figsize=(10,4.25),layout="constrained")
    for h, ax in zip((32,64), axes):
        for k in (1,3):
            data = [r for r in chains if r["family"] == f"width_{h}_{k}x{k}"]
            x = [int(r["long"].split("_")[1][1:]) for r in data]
            y = [r["delta_us"] for r in data]
            ax.errorbar(x,y,yerr=[[max(0,r["delta_us"]-r["lo95_us"]) for r in data],
                                  [max(0,r["hi95_us"]-r["delta_us"]) for r in data]],fmt="o-",label=f"{k}×{k}")
        ax.set(xlabel="Full output width W",ylabel="Board 10 − 2 layers (µs)",title=f"H={h}, K=N=32",xticks=(15,16,17,18))
        ax.grid(alpha=.22)
        ax.legend()
    fig.savefig(out/"kernel_width.png",dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    analyze(args.root,args.out)
