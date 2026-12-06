"""Measure DDR-swap traffic separately from tensor spans and external I/O."""
import argparse
import csv
import gzip
import importlib.util
import json
import re
import sys
from pathlib import Path

from axnn.backend.ax620e import spec


def table(path):
    return list(csv.DictReader(path.read_text().splitlines()))


def write(path,rows):
    if rows:
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def decoder():
    loc=Path(__file__).resolve().parents[1]/"conv_mac"
    sys.path.insert(0,str(loc))
    s=importlib.util.spec_from_file_location("conv_mac_audit",loc/"audit.py")
    mod=importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod


def mem_ranges(text,space):
    return [(int(a),int(b)) for a,b in re.findall(rf"{space}:\[(\d+):(\d+)\]",text)]


def allocation(log,name):
    m=re.search(rf"│\s+{name}\s+│\s+OCM\s+│\s+([\d,]+)\s+│",log)
    return int(m.group(1).replace(",","")) if m else None


def audit_case(root, m, replay_mod):
    p=root/m["case"]
    c=json.loads((p/"build/build_context.json").read_text())
    sg,=c["subgraphs"]
    assert sg["type"]=="NPU",p
    expected_interface=(f"x:[1,{m['bytes']}],U8;" if m["kind"]=="flat" else
                        f"x:[1,{m['rows']},{1 if m['kind'] in ('expand','reduce') else m['cols']}],U8;")
    assert c["io_info"].startswith(expected_interface),p
    a=sg["npu_graph_info"]
    view=p/"build/compiler/debug/subgraph_npu_0/b1"
    ev=[e for e in json.loads((view/"trace.json").read_text())["traceEvents"]
        if e.get("ph")=="X" and e.get("pid")=="npu-unchunked"]
    profile=table(view/"op_profile.csv")
    assert any(e["op"].startswith("produce") for e in profile),p
    assert any(e["op"].startswith("consume") for e in profile),p
    writes=[e for e in ev if e["name"].startswith("st:") and "ddr_swap:[" in e["args"].get("outputs","")]
    reads=[e for e in ev if e["name"].startswith("ld:") and "ddr_swap:[" in e["args"].get("inputs","")]
    assert bool(a["swap_bytes"])==bool(writes)==bool(reads),p
    log=(p/"build.log").read_text()
    pairs=[(e,t) for e in ev for k in ("inputs","outputs") for t in e["args"].get(k,"").splitlines()]
    mids=[(t,*r) for _,t in pairs if re.search(r"\bmid(?:\W|_)", t) for r in mem_ranges(t,"ocm_base")]
    # Addresses in trace usually describe an allocation, not a descriptor's
    # payload. These single full stores have a private mid allocation of the
    # same size at both ends and can be counted; do not sum span widths for a
    # tiled spill. External write counters can include tail padding.
    swap_write=0 if not writes else ""
    if len(writes)==1 and writes[0]["name"].startswith("st:mid_wr_ocm"):
        src,=mem_ranges(writes[0]["args"]["inputs"],"ocm_base")
        dst,=mem_ranges(writes[0]["args"]["outputs"],"ddr_swap")
        assert src[1]-src[0]==dst[1]-dst[0]==a["swap_bytes"]==int(m["bytes"]),p
        swap_write=dst[1]-dst[0]
    e0=min(writes,key=lambda e:e["ts"]) if writes else None
    details=[]
    for direction, events in (("write",writes),("read",reads)):
        for e in events:
            details.append(dict(case=p.name,kind=m["kind"],activation_bytes=m["bytes"],direction=direction,
                                name=e["name"],color=e.get("cname",""),ts_us=e["ts"],dur_us=e["dur"],
                                inputs=e["args"]["inputs"],outputs=e["args"]["outputs"]))
    sims="not_run"
    if replay_mod:
        try:
            for name, ref in (("input","reference.bin"),("check","check_reference.bin")):
                y, dbg=replay_mod.replay(p,name)
                assert y.tobytes()==(p/ref).read_bytes(),(p,name)
                if name=="input" and writes:
                    with gzip.open(p/"dispatch.log.gz","wt") as f:
                        f.write(dbg)
        except Exception as exc:
            sims="failed"
            (p/"simulation_error.log").write_text(str(exc)+"\n")
        else:
            sims="yes"
    return dict(**m,swap_bytes=a["swap_bytes"],swap_write_bytes=swap_write,
                swap_first_store_bytes=swap_write if len(writes)==1 else "",
                swap_stores=len(writes),swap_loads=len(reads),trace_first_name=e0["name"] if e0 else "",
                trace_first_color=e0.get("cname","") if e0 else "",trace_first_us=e0["ts"] if e0 else "",
                trace_first_duration_us=e0["dur"] if e0 else "",ddr_read_bytes=a["ddr_read_bytes"],
                ddr_write_bytes=a["ddr_write_bytes"],trace_est_us=a["estimated_cycles"]/800,
                max_mid_ocm_span_bytes=max((b-a for _,a,b in mids),default=0),
                mid_ocm_labels=";".join(sorted({t.split(" - ocm_base")[0] for t,a,b in mids})),
                allocation_ocm=allocation(log,"ocm_base"), allocation_total_ocm=allocation(log,"_vnpu_base"),
                allocation_reserved=allocation(log,"_runtime"), sim_matches=sims),details


def main(root,replay_sizes):
    rows,details=[],[]
    mod=decoder() if replay_sizes else None
    for m in table(root/"manifest.csv"):
        row,d=audit_case(root,m,mod if int(m["bytes"]) in replay_sizes else None)
        rows.append(row)
        details.extend(d)
    write(root/"trace_metrics.csv",rows)
    write(root/"swap_events.csv",details)
    env=spec.envs["VERIF_2VNPU"].memory_limits[spec.MemoryType.OCM]
    (root/"sdk_ocm.json").write_text(json.dumps(dict(npu2_total_bytes=env,reserved_bytes=spec.RUNTIME_RESERVED,
                                                 ocm_base_bytes=env-spec.RUNTIME_RESERVED),indent=2)+"\n")
    for kind in sorted({r["kind"] for r in rows}):
        r=[x for x in rows if x["kind"]==kind and x["swap_stores"]]
        print(kind,"red samples",len(r),"min bytes",min((int(x["bytes"]) for x in r),default=None))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--replay-bytes",nargs="*",type=int,default=[])
    a=ap.parse_args()
    main(a.root,a.replay_bytes)
