"""Extract task mapping/DDR estimates and optional decoded Conv/TENG configs."""
import argparse
import csv
import gzip
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np


def read(p):
    return list(csv.DictReader(p.read_text().splitlines()))


def write(p,rows):
    if rows:
        with p.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def load_decoder():
    p=Path(__file__).resolve().parents[1]/"conv_mac"
    sys.path.insert(0,str(p))
    s=importlib.util.spec_from_file_location("decoder",p/"audit.py")
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    return m


def audit(root,r,decoder):
    p=root/r["case"]
    if not (p/"build/compiled.axmodel").is_file():return None,[]
    ctx=json.loads((p/"build/build_context.json").read_text())
    sg,=ctx["subgraphs"];assert sg["type"]=="NPU",p
    hw=sg["npu_graph_info"]
    v=p/"build/compiler/debug/subgraph_npu_0/b1"
    t=[e for e in json.loads((v/"trace.json").read_text())["traceEvents"] if e.get("ph")=="X" and e.get("pid")=="npu-unchunked"]
    w=[e for e in t if "ddr_swap:[" in e["args"].get("outputs","")]
    l=[e for e in t if "ddr_swap:[" in e["args"].get("inputs","")]
    ce=[e for e in t if e["tid"].startswith("conv") and e["args"].get("outputs")]
    te=[e for e in t if e["tid"].startswith("teng") and e["args"].get("outputs")]
    post=[e for e in t if "postop" in e["name"] and e["args"].get("outputs")]
    glue=[e for e in t if "glue_" in e["name"] and e["args"].get("outputs")]
    rows=read(v/"op_profile.csv")
    row=dict(**r,**{k:hw[k] for k in ("ddr_read_bytes","ddr_write_bytes","param_bytes","swap_bytes")},
             compiler_macs=ctx["macs"], trace_span_us=hw["estimated_cycles"]/800,
             conv_jobs=len(ce),teng_jobs=len(te),conv_work_us=sum(e["dur"] for e in ce),
             teng_work_us=sum(e["dur"] for e in te),post_jobs=len(post),post_lanes=";".join(sorted({e["tid"] for e in post})),
             glue_jobs=len(glue),glue_lanes=";".join(sorted({e["tid"] for e in glue})),
             swap_store_jobs=len(w),swap_load_jobs=len(l),
             swap_names=";".join(sorted({e["args"]["outputs"].split(" - ddr_swap")[0].splitlines()[-1] for e in w})),
             op_types=";".join(sorted({e["type"] for e in rows})),sim="not_run",sim_max_abs="",sim_exact_pct="",
             conv_post_mode="",conv_post_add_mode="",conv_rdma1_jobs="",teng_calc_starts="")
    if decoder:
        try:
            y,dbg=decoder.replay(p)
            y=y.tobytes(); (p/"sim_y.bin").write_bytes(y)
            z=np.frombuffer(y,np.int8).astype(np.int16)
            ref=np.fromfile(p/"reference.bin",dtype=np.int8).astype(np.int16)
            err=np.abs(ref-z)
            row.update(sim="yes",sim_max_abs=int(err.max()),sim_exact_pct=100*np.mean(err==0))
            with gzip.open(p/"dispatch.log.gz","wt") as f:f.write(dbg)
            regs=[x for x in decoder.conv_records(p,dbg) if x["compute"]]
            modes=lambda suffix:";".join(sorted(set(re.findall(rf"cfg.conv.conv_core.layer_cfg.{suffix} = (\d+)",dbg)))) or "0/default"
            row.update(conv_post_mode=modes("post_mode"),conv_post_add_mode=modes("post_add_mode"),
                       conv_rdma1_jobs=sum(x["rdma1"]>0 for x in regs),
                       teng_calc_starts=dbg.count("cfg.teng.teng_core.start_cfg.compute_start = 1"))
        except Exception as e:
            row["sim"]="failed"
            (p/"simulation_error.log").write_text(str(e)+"\n")
    events=[dict(case=p.name,direction=d,name=e["name"],lane=e["tid"],ts=e["ts"],dur=e["dur"],
                 inputs=e["args"].get("inputs",""),outputs=e["args"].get("outputs","")) for d,es in (("st",w),("ld",l)) for e in es]
    return row,events


def main(r,sizes,cases):
    rows,events=[],[]
    d=load_decoder() if sizes or cases else None
    for a in read(r/"manifest.csv"):
        replay=(int(a["h"]) in sizes and int(a["depth"])==1) or a["case"] in cases
        row,ev=audit(r,a,d if replay else None)
        if row:rows.append(row);events.extend(ev)
        else:print("missing",a["case"])
    write(r/"trace_metrics.csv",rows);write(r/"swap_events.csv",events)
    print(r,len(rows),len(events))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--replay-h",type=int,nargs="*",default=[])
    p.add_argument("--replay-case",nargs="*",default=[])
    a=p.parse_args();main(a.root,a.replay_h,a.replay_case)
