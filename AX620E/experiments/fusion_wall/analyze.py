"""Compare paired timings, graph-interface bytes and static DDR counters."""
import argparse
import csv
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(p):return list(csv.DictReader(p.read_text().splitlines()))


def save(p,rows):
    if rows:
        with p.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def analyze(r,out,label):
    expected=[(s,t,i) for s in (630,631) for t in range(24) for i in range(5)]
    meta={x["case"]:x for x in read(r/"trace_metrics.csv")}
    raw=defaultdict(list)
    for x in read(r/"latency.csv"):raw[x["case"]].append(tuple(int(x[k]) for k in ("seed","round","repeat","ns")))
    failed=(r/"failed_cases.txt").read_text().splitlines()
    assert set(meta)==set(raw)|set(failed) and not set(failed)&set(raw)
    board=(r/"board_state.txt").read_text().splitlines()
    assert board.count("800000000")==board.count("disable")==3
    rows,valid,paired=[],{},{}
    for name,m in meta.items():
        ok=False; p=r/name
        fields=dict(status="runtime_error",max_abs="",exact_pct="",sim_board_equal="",p50_us="",p95_us="",mac_per_cycle="",traffic_GB_s="",minimum_IO_GB_s="",samples=0)
        if name in raw:
            a=np.array(sorted(raw[name]));assert list(map(tuple,a[:,:3]))==expected
            us=a[:,3]/1000;med=np.median(us)
            errs=[]
            for s in ("","check_"):
                actual=np.fromfile(p/(s+"y.bin"),np.int8).astype(np.int16)
                ref=np.fromfile(p/(s+"reference.bin"),np.int8).astype(np.int16)
                assert actual.size==ref.size and ref.size>0
                errs.append(np.abs(actual-ref))
            e=np.concatenate(errs)
            ok=np.max(e)<=int(m["act"]=="silu")
            fields.update(status="ok" if ok else "wrong_output",max_abs=int(e.max()),exact_pct=np.mean(e==0)*100,
                          p50_us=med,p95_us=np.percentile(us,95),mac_per_cycle=int(m["macs"])/(800*med),
                          traffic_GB_s=(int(m["ddr_read_bytes"])+int(m["ddr_write_bytes"]))/(1000*med),
                          minimum_IO_GB_s=(int(m["in_bytes"])+int(m["out_bytes"]))/(1000*med),samples=len(us))
            if (p/"sim_y.bin").is_file(): fields["sim_board_equal"]=(p/"sim_y.bin").read_bytes()==(p/"y.bin").read_bytes()
            paired[name]=np.median(us.reshape(2,24,5),axis=2)
        row=dict(**m,**fields); rows.append(row)
        if ok:valid[(m["h"],m["act"],m["variant"],m["depth"])]=row
    save(out/f"{label}_models.csv",rows)
    rng=np.random.default_rng(620); boot=rng.integers(0,24,(10000,2,24))
    def cmp(a,b):
        x=a["case"];y=b["case"]
        d=paired[y]-paired[x]; lo,hi=np.quantile(np.median(d[np.arange(2)[None,:,None],boot],axis=(1,2)),[.025,.975])
        return dict(base=x,other=y,base_p50_us=a["p50_us"],other_p50_us=b["p50_us"],slowdown=b["p50_us"]/a["p50_us"],
                    paired_delta_us=np.median(d),lo95_us=lo,hi95_us=hi,
                    **{f"delta_{k}":int(b[k])-int(a[k]) for k in ("ddr_read_bytes","ddr_write_bytes","swap_bytes","in_bytes","out_bytes","macs")})
    if label=="fusion":
        comparisons=[]
        for (h,act,v,d),b in valid.items():
            a=valid.get((h,act,"direct",d))
            if a and v!="direct":
                eq=(r/a["case"]/"build/compiled.axmodel").read_bytes()==(r/b["case"]/"build/compiled.axmodel").read_bytes()
                comparisons.append(dict(axmodel_byte_equal=eq,**cmp(a,b)))
        save(out/"fusion_pairs.csv",comparisons)
    if label=="wall":
        comparisons=[]
        dw=[]
        chains=[]
        for (h,act,v,d),b in valid.items():
            if v=="separable":
                a=valid.get((h,act,"dense",d))
                if a:
                    assert a["macs"]==b["macs"]
                    comparisons.append(dict(h=h,case=act,arithmetic_MAC=a["macs"],dense_MAC_cycle=a["mac_per_cycle"],
                                            separable_MAC_cycle=b["mac_per_cycle"],**cmp(a,b)))
            if v=="dw" and d=="1":
                ideal=(int(b["in_bytes"])+int(b["out_bytes"]))/6400
                est=(int(b["ddr_read_bytes"])+int(b["ddr_write_bytes"]))/6400
                bw_roof=int(b["macs"])/(ideal*800)
                dw.append(dict(h=h,p50_us=b["p50_us"],mac_per_cycle=b["mac_per_cycle"],nominal_IO_floor_us=ideal,
                               nominal_reported_bytes_floor_us=est,nominal_max_mac_cycle=bw_roof,
                               board_vs_ideal_io=b["p50_us"]/ideal,board_vs_estimated_bytes_floor=b["p50_us"]/est,
                               board_vs_equal_precision_dense_2048=2048/b["mac_per_cycle"],logical_io_GB_s=b["minimum_IO_GB_s"],
                               compiler_traffic_GB_s=b["traffic_GB_s"],logical_intensity=int(b["macs"])/(int(b["in_bytes"])+int(b["out_bytes"])) ))
            if v=="dw" and d=="6":
                a=valid.get((h,act,v,"2"))
                if a:
                    m=cmp(a,b)
                    usable=m["lo95_us"]>0 and m["delta_ddr_read_bytes"]==m["delta_ddr_write_bytes"]==0
                    chains.append(dict(h=h,matched_external_traffic=usable,
                                       incremental_MAC_cycle=m["delta_macs"]/(800*m["paired_delta_us"]) if usable else "",
                                       mixed_path_MAC_cycle=m["delta_macs"]/(800*m["paired_delta_us"]) if m["lo95_us"]>0 else "",**m))
        save(out/"equal_mac.csv",comparisons);save(out/"dw_roofline.csv",dw);save(out/"dw_chain.csv",chains)
    if label=="stream":
        comparisons=[]
        for (h,act,v,d),b in valid.items():
            a=valid.get((h,"mem","transpose",d))
            if v=="dw" and a:
                assert a["in_bytes"]==b["in_bytes"] and a["out_bytes"]==b["out_bytes"]
                comparisons.append(dict(h=h,transpose_logical_GB_s=a["minimum_IO_GB_s"],dw_logical_GB_s=b["minimum_IO_GB_s"],
                                        dw_MAC_cycle=b["mac_per_cycle"],dw_vs_6p4=(6400*b["p50_us"])/(int(b["in_bytes"])+int(b["out_bytes"])),
                                        **cmp(a,b)))
        save(out/"stream_pairs.csv",comparisons)
    print(label,"timed",len(raw),"valid",len(valid),"failed",len(failed),"timings",sum(map(len,raw.values())))
    if (r/"swap_events.csv").exists(): (out/f"{label}_swap_events.csv").write_bytes((r/"swap_events.csv").read_bytes())


def pack(out,runs):
    with tarfile.open(out,"w:gz",compresslevel=4) as tar:
        for name,root in runs:
            for p in ("manifest.csv","trace_metrics.csv","swap_events.csv","groups.txt","latency.csv","board_state.txt","failed_cases.txt"):
                if (root/p).is_file():tar.add(root/p,arcname=f"{name}/{p}")
            for d in sorted(root.glob("h*_d*")):
                files=("model.onnx","config.json","build.log","preflight.log","simulation_error.log","dispatch.log.gz",
                       "build/compiled.axmodel","build/build_context.json","build/compiler/debug/subgraph_npu_0/b1/op_profile.csv",
                       "build/compiler/debug/subgraph_npu_0/b1/trace.json")
                for p in files:
                    if (d/p).is_file():tar.add(d/p,arcname=f"{name}/{d.name}/{p}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("fusion",type=Path);p.add_argument("wall",type=Path);p.add_argument("frontend",type=Path,nargs="*")
    p.add_argument("--stream",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    analyze(a.fusion,a.out,"fusion");analyze(a.wall,a.out,"wall")
    if a.stream:analyze(a.stream,a.out,"stream")
    pack(a.out/"evidence.tar.gz",[("fusion",a.fusion),("wall",a.wall)]+[(f"frontend{i}",p) for i,p in enumerate(a.frontend)]
         +([("stream",a.stream)] if a.stream else []))
