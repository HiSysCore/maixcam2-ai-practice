"""Render fusion and measured bandwidth comparisons."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(p):return list(csv.DictReader(p.read_text().splitlines()))


def plot(root):
    fig,axs=plt.subplots(1,3,figsize=(14,4.4),layout="constrained")
    data=read(root/"fusion_pairs.csv")
    modes=["reshape","transpose","cast_roundtrip","cast","tap"]
    acts=["relu","silu","add"]
    for i,v in enumerate(modes):
        y=[next(float(r["paired_delta_us"]) for r in data if r["other"]==f"h224_w224_{a}_{v}_d1") for a in acts]
        axs[0].bar(np.arange(3)+(i-2)*.15,y,.15,label=v)
    axs[0].set(xticks=range(3),xticklabels=acts,ylabel="Paired latency increase (µs)",title="Fusion probes: 224×224×32")
    axs[0].legend(fontsize=8)
    data=read(root/"equal_mac.csv")
    for case in ("n72","n144"):
        d=sorted((r for r in data if r["case"]==case),key=lambda r:int(r["h"]))
        axs[1].plot([int(r["h"]) for r in d],[float(r["slowdown"]) for r in d],"o-",label=case)
        for r in d:
            if int(r["delta_swap_bytes"]):axs[1].scatter(int(r["h"]),float(r["slowdown"]),marker="x",c="red",s=100)
    axs[1].axhline(1,c="grey",ls=":");axs[1].set(xlabel="Output width/height",ylabel="DW+PW / dense latency",title="Equal nominal MACs");axs[1].legend()
    data=read(root/"stream_models.csv")
    for v,field,label in (("transpose","minimum_IO_GB_s","Transpose: logical bytes"),("dw","minimum_IO_GB_s","DW: logical bytes"),("dw","traffic_GB_s","DW: compiler bytes")):
        d=sorted((r for r in data if r["variant"]==v and r["status"]=="ok"),key=lambda r:int(r["h"]))
        axs[2].plot([int(r["h"]) for r in d],[float(r[field]) for r in d],".-",label=label)
    axs[2].axhline(6.4,label="6.4 GB/s nominal reference",ls="--",c="grey")
    axs[2].set(xlabel="Output width/height",ylabel="Bytes / measured latency (GB/s)",title="DDR streaming control");axs[2].legend(fontsize=8)
    for ax in axs:ax.grid(axis="y",alpha=.25)
    fig.savefig(root/"summary.png",dpi=175);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("results",type=Path);a=p.parse_args();plot(a.results)
