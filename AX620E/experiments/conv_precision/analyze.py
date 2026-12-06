"""Pair measured Conv chains and compute effective logical MAC/NPU clock."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FREQ_MHZ = 800


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, out):
    out.mkdir(exist_ok=True,parents=True)
    state = (root/"board_state.txt").read_text().splitlines()
    assert state.count("800000000") == state.count("disable") == 3, state
    models = {r["case"]:r for r in read(root/"audit.csv")}
    group_file = root/"board_groups.txt" if (root/"board_groups.txt").is_file() else root/"groups.txt"
    groups = {k:v for k,*v in (l.split() for l in group_file.read_text().splitlines())}
    data = defaultdict(list)
    for r in read(root/"latency.csv"):
        data[r["case"]].append(tuple(int(r[k]) for k in ("seed","round","repeat","ns")))
        assert r["case"] in groups[r["family"]]
    assert set(data) == set(models) == {k for cases in groups.values() for k in cases}
    expected = [(s,r,j) for s in (630,631) for r in range(24) for j in range(5)]
    summaries, samples = [],{}
    for name, raw in data.items():
        p = root/name
        row = models[name]
        assert row["numerical_check"] == "True", name
        assert (p/"y.bin").read_bytes() == (p/"sim_y.bin").read_bytes(), name
        assert (p/"check_y.bin").read_bytes() == (p/"sim_check_y.bin").read_bytes(), name
        a = np.array(sorted(raw))
        assert [tuple(r) for r in a[:,:3]] == expected and min(a[:,-1])>0, name
        us = a[:,-1]/1000
        samples[name] = np.median(us.reshape(2,24,5),axis=-1)
        summaries.append(dict(**row, board_samples=len(us), board_p50_us=np.median(us), board_p95_us=np.percentile(us,95)))
    resample = np.random.default_rng(630).integers(0,24,(10000,2,24))
    result = []
    for _, cases in groups.items():
        depths = {int(models[k]["depth"]):k for k in cases}
        for short,long in ((2,10),(2,18),(10,18)):
            a,b = depths[short],depths[long]
            ma,mb = models[a],models[b]
            dt = samples[b]-samples[a]
            med = np.median(dt)
            lo,hi = np.percentile(np.median(dt[np.arange(2)[None,:,None],resample],axis=(1,2)),[2.5,97.5])
            macs = int(mb["macs"])-int(ma["macs"])
            assert macs > 0 and lo > 0, (a,b)
            delta = lambda k:int(mb[k])-int(ma[k])
            result.append(dict(**{k:ma[k] for k in ("mode","act","weight","execution_weight","output","io_output","engine","h","w","c")},
                               short=short,long=long, extra_macs=macs, delta_us=med, lo_us=lo, hi_us=hi,
                               mac_per_cycle=macs/(FREQ_MHZ*med),lo_mac_per_cycle=macs/(FREQ_MHZ*hi),
                               hi_mac_per_cycle=macs/(FREQ_MHZ*lo), logical_tops=macs*2e-6/med,
                               act_modes=ma["act_modes"],weight_modes=ma["weight_modes"],
                               extra_ddr_read=delta("ddr_read_bytes"),extra_ddr_write=delta("ddr_write_bytes"),
                               extra_swap=delta("swap_bytes"),extra_conv0=delta("conv0"),extra_conv1=delta("conv1"),
                               extra_teng_other=delta("other_teng_jobs"),extra_conv_lane_cycles=delta("conv_lane_cycles"),
                               extra_conv_active_cycles=delta("conv_active_cycles"),
                               extra_teng_conv_cycles=delta("teng_conv_cycles")))
    write(out/"models.csv",summaries)
    write(out/"throughput.csv",result)
    print(f"{len(models)} validated models; {sum(len(t) for t in data.values())} board timings")
    plot(result,out)


def plot(rows,out):
    fig, axes = plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for target,ax in zip(("CONV","TENG"),axes):
        d = [r for r in rows if r["engine"]==target and (r["short"],r["long"])==(2,18)]
        dims = list(dict.fromkeys((r["h"],r["w"],r["c"]) for r in d))
        for mode in dict.fromkeys(r["mode"] for r in d):
            line = [r for r in d if r["mode"]==mode]
            ax.plot([dims.index((r["h"],r["w"],r["c"])) for r in line],
                    [r["mac_per_cycle"] for r in line],"o-",label=mode)
        ax.set(xticks=range(len(dims)),xticklabels=[f"{int(h)*int(w)}×{c}×{c}" for h,w,c in dims],
               xlabel="Equivalent MatMul (M×K×N)",ylabel="Effective logical MAC/NPU cycle",title=f"{target}: 18 − 2 layers")
        ax.tick_params(axis="x",rotation=25)
        ax.grid(axis="y",alpha=.25)
        if d:
            ax.legend(fontsize=8)
    fig.savefig(out/"throughput.png",dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    analyze(a.root,a.out)
