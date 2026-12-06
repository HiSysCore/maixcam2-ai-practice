"""Summarize W4A16 board measurements and pack the auditable evidence."""
import argparse
import csv
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, out):
    state = (root/"board_state.txt").read_text().splitlines()
    assert state.count("800000000")==state.count("disable")==3, state
    rows = read(root/"summary.csv")
    timings, paired, output = defaultdict(list), {}, []
    for r in read(root/"latency.csv"):
        timings[r["case"]].append(tuple(int(r[k]) for k in ("seed","round","repeat","ns")))
    expected = [(s,r,j) for s in (630,631) for r in range(24) for j in range(5)]
    cases = defaultdict(dict)
    for r in rows:
        n, d = r["case"], int(r["depth"])
        if r["status"] != "verified":
            assert n not in timings
            output.append(dict(**r,board_p50_us="",board_p95_us="",samples=0))
            continue
        assert r["board_match"]=="yes", r
        a = np.array(sorted(timings[n]))
        assert [tuple(x) for x in a[:,:3]] == expected and a[:,-1].min()>0, r
        us = a[:,-1]/1000
        paired[n] = np.median(us.reshape(2,24,5),axis=-1)
        output.append(dict(**r,board_p50_us=np.median(us),board_p95_us=np.percentile(us,95),samples=len(us)))
        cases[n.rsplit("_d",1)[0]][d] = r
    assert set(timings)==set(paired)
    write(out/f"{root.name}_models.csv",output)
    compiled_controls = []
    by_case = {r["case"]:r for r in rows}
    for r in rows:
        if r["act"] not in ("BF16","FP16") or r["model_weight"]!="S4":
            continue
        alt = r["case"].replace("_s4_",f"_{r['act'].lower()}_")
        if alt not in by_case:
            continue
        a,b = root/r["case"],root/alt
        eq = (a/"build/compiled.axmodel").read_bytes() == (b/"build/compiled.axmodel").read_bytes()
        y_eq = all((a/n).is_file() and (b/n).is_file() and (a/n).read_bytes()==(b/n).read_bytes()
                   for n in ("y.bin","check_y.bin"))
        if root.name=="probe":
            assert eq and y_eq, r
        compiled_controls.append(dict(case=r["case"],pre_dequantized=alt,axmodel_byte_equal=eq,outputs_byte_equal=y_eq))
    if compiled_controls:
        write(out/f"{root.name}_floating_controls.csv",compiled_controls)
    resample = np.random.default_rng(620).integers(0,24,(10000,2,24))
    rates = []
    for members in cases.values():
        for low,high in ((2,10),(2,18),(10,18)):
            if low not in members or high not in members:
                continue
            a,b = members[low],members[high]
            delta = paired[b["case"]]-paired[a["case"]]
            t = np.median(delta)
            lo,hi = np.percentile(np.median(delta[np.arange(2)[None,:,None],resample],axis=(1,2)),[2.5,97.5])
            macs = int(b["macs"])-int(a["macs"])
            assert lo>0 and macs>0
            rates.append(dict(**{k:a[k] for k in ("act","model_weight","h","w","c","trace_lanes","act_modes","weight_modes")},
                              low=low,high=high,extra_macs=macs,delta_us=t,lo95_us=lo,hi95_us=hi,
                               mac_per_cycle=macs/(t*800),lo95_mac_cycle=macs/(hi*800),hi95_mac_cycle=macs/(lo*800),
                              equivalent_tops=2e-6*macs/t,
                              **{f"extra_{k}":int(b[k])-int(a[k]) for k in
                                 ("ddr_read_bytes","ddr_write_bytes","swap_bytes","trace_conv_lane_cycles")}))
    if rates:
        write(out/f"{root.name}_throughput.csv",rates)
        comparison = []
        lookup = {(r["act"],r["model_weight"],r["h"],r["w"],r["c"],r["low"],r["high"]):r for r in rates}
        for r in rates:
            if r["model_weight"]!="S4":
                continue
            w_ref = "S8" if r["act"] in ("S16","U16") else r["act"]
            baseline = lookup.get((r["act"],w_ref,r["h"],r["w"],r["c"],r["low"],r["high"]))
            if baseline:
                comparison.append(dict(**{k:r[k] for k in ("act","h","w","c","low","high")},
                                       baseline_weight=w_ref, w4_mac_cycle=r["mac_per_cycle"],
                                       baseline_mac_cycle=baseline["mac_per_cycle"],
                                       speedup=r["mac_per_cycle"]/baseline["mac_per_cycle"]))
        if comparison:
            write(out/f"{root.name}_comparisons.csv",comparison)
    print(root.name,len(paired),sum(len(x) for x in timings.values()))


def archive(path, runs):
    top = ("summary.csv","groups.txt","board_state.txt","latency.csv","audit.log","board_audit.log")
    per = ("model.onnx","config.json","build.log","dispatch.log.gz","replay_error.txt","input/x.bin","check/x.bin",
           "input_reference.npy","check_reference.npy","sim_y.bin","sim_check_y.bin","y.bin","check_y.bin",
           "build/compiled.axmodel","build/build_context.json","build/compiler/debug/subgraph_npu_0/b1/trace.json",
           "build/compiler/debug/subgraph_npu_0/b1/op_profile.csv")
    with tarfile.open(path,"w:gz",compresslevel=3) as f:
        for run in runs:
            files = list(top)+[r["case"]+"/"+name for r in read(run/"summary.csv") for name in per]
            for name in files:
                if (run/name).is_file():
                    f.add(run/name,arcname=f"{run.name}/{name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work",type=Path)
    ap.add_argument("out",type=Path)
    ns = ap.parse_args()
    ns.out.mkdir(parents=True,exist_ok=True)
    runs = [ns.work/name for name in ("probe","sweep")]
    for run in runs:
        analyze(run,ns.out)
    archive(ns.out/"evidence.tar.gz",runs)
