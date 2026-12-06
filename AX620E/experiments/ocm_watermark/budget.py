"""Prepare fixed-graph probes with exact compiler OCM budgets in bytes."""
import argparse
import csv
import json
from pathlib import Path

from prepare import generate


FULL = 2519040
CASES = (1925120, 2228224, 2330624)


def coarse(size):
    # Probe the local budget window without exceeding the full NPU2 default.
    top = min(FULL, size+256*1024)
    return sorted(set(range(size+112*1024,top+1,16*1024))|{top})


def refine(previous, size, step, padding):
    rows = list(csv.DictReader(previous.read_text().splitlines()))
    budgets = set()
    for kind in ("expand","reduce"):
        a = sorted((int(r["budget_bytes"]),int(r["swap_stores"])>0) for r in rows
                   if r["kind"]==kind and int(r["bytes"])==size)
        for (lo,s),(hi,t) in zip(a,a[1:]):
            if s!=t:
                budgets.update(range(max(0,lo-padding),min(FULL,hi+padding)+1,step))
                budgets.update((lo,hi))
    return sorted(budgets)


def prepare(root,sizes,previous,step,padding,selected):
    root.mkdir(parents=True,exist_ok=True)
    rows,groups=[],[]
    for size in sizes:
        if selected:
            budgets=selected
        elif previous:
            budgets=refine(previous,size,step,padding)
        else:
            budgets=coarse(size)
        if not budgets:
            raise ValueError(f"No bracket for intermediate size {size}")
        if any(b<=65536 or b>FULL for b in budgets):
            raise ValueError(f"Budget must fit NPU2: {budgets}")
        for kind in ("expand","reduce"):
            cases=[]
            for budget in budgets:
                m=generate(root,kind,size,256,budget/1024**2)
                dest=m["case"].removesuffix("_d2")+f"_b{budget}_d2"
                (root/m["case"]).rename(root/dest)
                cfg=json.loads((root/dest/"config.json").read_text())
                assert cfg["debug"]["ocm_size"]*1024**2==budget
                rows.append(dict(**(m|{"case":dest}),budget_bytes=budget))
                cases.append(dest)
            groups.append(f"{kind}_{size} {' '.join(cases)}")
    with (root/"manifest.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root/"groups.txt").write_text("\n".join(groups)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--sizes",nargs="+",type=int,default=CASES)
    p.add_argument("--previous",type=Path)
    p.add_argument("--step",type=int,default=1024)
    p.add_argument("--padding",type=int,default=0)
    p.add_argument("--budgets",nargs="+",type=int)
    a=p.parse_args()
    prepare(a.root,a.sizes,a.previous,a.step,a.padding,a.budgets)
