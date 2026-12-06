"""Combine board timing, verified outputs and trace evidence for OCM watermarks."""
import argparse
import csv
import tarfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return list(csv.DictReader(path.read_text().splitlines()))


def write(path,rows):
    if rows:
        with path.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def analyze(root,out):
    states=(root/"board_state.txt").read_text().splitlines()
    assert states.count("800000000")==states.count("disable")==3,states
    trace={r["case"]:r for r in read(root/"trace_metrics.csv")}
    groups={n:f for f,*names in (line.split() for line in (root/"groups.txt").read_text().splitlines()) for n in names}
    samples=defaultdict(list)
    for r in read(root/"latency.csv"):
        assert groups[r["case"]]==r["family"]
        samples[r["case"]].append(tuple(int(r[k]) for k in ("seed","round","repeat","ns")))
    assert set(trace)==set(samples)==set(groups)
    expected=[(s,r,j) for s in (630,631) for r in range(24) for j in range(5)]
    result=[]
    median_by_round={}
    for name,r in trace.items():
        p=root/name
        for check,ref in (("y.bin","reference.bin"),("check_y.bin","check_reference.bin")):
            assert (p/check).read_bytes()==(p/ref).read_bytes(),(p,check)
        a=np.array(sorted(samples[name]))
        assert [tuple(row) for row in a[:,:3]]==expected and a[:,-1].min()>0,name
        us=a[:,-1]/1000
        median_by_round[name]=np.median(us.reshape(2,24,5),axis=2)
        med=np.median(us)
        result.append(dict(**r,board_p50_us=med,board_p95_us=np.percentile(us,95),
                           effective_GB_s=int(r["bytes"])/(med*1000),board_samples=len(us)))
    write(out/f"{root.name}.csv",result)
    event_file=root/"swap_events.csv"
    if event_file.exists():
        (out/f"{root.name}_swap_events.csv").write_bytes(event_file.read_bytes())

    edges=[]
    rng=np.random.default_rng(630)
    boot=rng.integers(0,24,(10000,2,24))
    for kind in sorted({r["kind"] for r in result}):
        d=sorted((r for r in result if r["kind"]==kind),key=lambda r:int(r["bytes"]))
        for a,b in zip(d,d[1:]):
            pa,pb=a["case"],b["case"]
            if groups[pa] != groups[pb]:
                continue
            t=median_by_round[pb]-median_by_round[pa]
            lo,hi=np.percentile(np.median(t[np.arange(2)[None,:,None],boot],axis=(1,2)),[2.5,97.5])
            edges.append(dict(kind=kind,before_bytes=a["bytes"],after_bytes=b["bytes"],before_stores=a["swap_stores"],
                              after_stores=b["swap_stores"],latency_delta_us=np.median(t),lo95_us=lo,hi95_us=hi,
                              throughput_change_pct=(b["effective_GB_s"]/a["effective_GB_s"]-1)*100))
    write(out/f"{root.name}_paired.csv",edges)
    print(root.name,len(result),sum(len(a) for a in samples.values()))
    return result


def plot(data,out):
    fig,axs=plt.subplots(2,len(data),figsize=(6.3*len(data),7),layout="constrained",squeeze=False)
    for i,(label,rows) in enumerate(data):
        for kind in sorted({r["kind"] for r in rows}):
            d=sorted((r for r in rows if r["kind"]==kind),key=lambda r:int(r["bytes"]))
            xs=np.array([int(r["bytes"])/1024 for r in d])
            sw=np.array([int(r["swap_stores"])>0 for r in d])
            for j,field in enumerate(("board_p50_us","effective_GB_s")):
                y=np.array([r[field] for r in d])
                axs[j,i].plot(xs,y,"o-",ms=3,label=kind)
                axs[j,i].scatter(xs[sw],y[sw],marker="x",color="#b21f2d",s=48,zorder=3)
        axs[0,i].set_title(label+" (red × = DDR spill)")
        axs[0,i].set_ylabel("Board P50 (µs)")
        axs[1,i].set_ylabel("Mid size / board P50 (GB/s)")
        for row in axs:
            row[i].set_xlabel("Logical intermediate size (KiB)")
            row[i].grid(alpha=.22)
            row[i].legend()
    fig.savefig(out/"watermark.png",dpi=180)
    plt.close(fig)


def archive(path,runs):
    tops=("manifest.csv","groups.txt","board_state.txt","latency.csv","trace_metrics.csv","swap_events.csv","sdk_ocm.json")
    per=("config.json","model.onnx","build.log","dispatch.log.gz","simulation_error.log","build/compiled.axmodel","build/build_context.json",
         "build/compiler/debug/subgraph_npu_0/b1/trace.json","build/compiler/debug/subgraph_npu_0/b1/op_profile.csv")
    with tarfile.open(path,"w:gz",compresslevel=5) as tar:
        for r in runs:
            for f in (*tops,*(f"{m['case']}/{p}" for m in read(r/"manifest.csv") for p in per)):
                if (r/f).is_file():
                    tar.add(r/f,arcname=f"{r.name}/{f}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("runs",type=Path,nargs="+")
    p.add_argument("--compile-only",type=Path,nargs="*",default=[])
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    d=[]
    for run in a.runs:
        rows=analyze(run,a.out)
        if run.name in ("main","measured","edge"):
            d.append((run.name,rows))
    if d:
        plot(d,a.out)
    for run in a.compile_only:
        for f in ("trace_metrics.csv","swap_events.csv","sdk_ocm.json"):
            if (run/f).exists():
                (a.out/f"{run.name}_{f}").write_bytes((run/f).read_bytes())
    archive(a.out/"evidence.tar.gz",a.runs+a.compile_only)
