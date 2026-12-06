"""Join budget scans and bound minimal compiler capacity for each fixed graph."""
import argparse
import csv
import tarfile
from collections import defaultdict
from pathlib import Path


def read(path):
    return list(csv.DictReader(path.read_text().splitlines()))


def brackets(runs):
    cases=defaultdict(dict)
    for root in runs:
        for r in read(root/"trace_metrics.csv"):
            b=int(r["budget_bytes"])
            assert b==int(r["allocation_total_ocm"]),r
            key=(r["kind"],int(r["bytes"]))
            old=cases[key].get(b)
            if old:
                assert old["swap_stores"]==r["swap_stores"], (old,r)
            basis=root/r["case"]/"model.onnx"
            if cases[key]:
                assert basis.read_bytes()==next(iter(cases[key].values()))["model"].read_bytes(),basis
            cases[key][b]=r|{"model":basis}
    edges=[]
    for (kind,size),points in sorted(cases.items()):
        result=sorted((b,bool(int(r["swap_stores"]))) for b,r in points.items())
        for (lo,s),(hi,t) in zip(result,result[1:]):
            if s!=t:
                r=points[lo]
                reserve=int(r["allocation_reserved"])
                edges.append(dict(kind=kind,mid_bytes=size,lower_budget_bytes=lo,upper_budget_bytes=hi,
                                  lower_allocatable_bytes=lo-reserve,upper_allocatable_bytes=hi-reserve,
                                  lower_margin_bytes=lo-reserve-size,upper_margin_bytes=hi-reserve-size,
                                  lower_95pct_minus_mid_bytes=round((lo-reserve)*.95-size,4),
                                  upper_95pct_minus_mid_bytes=round((hi-reserve)*.95-size,4),
                                  lower_swap=s,upper_swap=t,lower_swap_bytes=points[lo]["swap_bytes"],
                                  upper_swap_bytes=points[hi]["swap_bytes"],gap_bytes=hi-lo))
    return edges


def archive(out,runs):
    with tarfile.open(out,"w:gz",compresslevel=4) as f:
        for r in runs:
            for p in ("manifest.csv","groups.txt","trace_metrics.csv","swap_events.csv","board_state.txt","latency.csv"):
                if (r/p).is_file():
                    f.add(r/p,arcname=f"{r.name}/{p}")
            for m in read(r/"manifest.csv"):
                for p in ("model.onnx","config.json","build.log","dispatch.log.gz","build/compiled.axmodel",
                          "build/build_context.json","build/compiler/debug/subgraph_npu_0/b1/trace.json"):
                    path=r/m["case"]/p
                    if path.is_file():
                        f.add(path,arcname=f"{r.name}/{m['case']}/{p}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("runs",nargs="+",type=Path)
    p.add_argument("--archive",type=Path)
    a=p.parse_args()
    rows=brackets(a.runs)
    assert rows
    with a.out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if a.archive:
        archive(a.archive,a.runs)
