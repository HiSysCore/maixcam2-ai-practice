"""Check the simulator against the integer reference and record compiled task costs."""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "conv_mac"))
from audit import DEBUG_VIEW, conv_records, replay
from prepare import write_csv


FREQ_MHZ = 800
MODE_FIELDS = ("conv_mode", "mac_16p4oc_mode", "ocb_mode", "small_pixel_mode",
               "small_ic_mode", "small_oc_mode", "small_ic_opt", "post_add_mode")


def inspect(args):
    root, row = args
    case = root / row["case"]
    y, log = replay(case)
    if y.tobytes() != (case / "reference.bin").read_bytes():
        raise ValueError(f"Simulator output mismatch: {case.name}")
    cfg = conv_records(case, log)
    jobs = [r for r in cfg if r["compute"]]
    loads = [r for r in cfg if r["load"] and r["weight_enable"]]
    lane = row["mode"].removesuffix("_only")
    assert all(r["lane"] == lane for r in cfg), case
    assert all(r["kh"] == r["kw"] == 1 and r["act_mode"] == r["weight_mode"] == 2
               and not r["sparsity_en"] and not r["rdma1"] and r["ofm_mode"] == 1 for r in jobs), case

    context = json.loads((case / "build/build_context.json").read_text())
    subgraph, = context["subgraphs"]
    h, w, k, n = (int(row[key]) for key in ("h", "w", "k", "n"))
    assert subgraph["type"] == "NPU" and context["macs"] == h * w * k * n * int(row.get("depth", 1)), case
    hw = subgraph["npu_graph_info"]
    assert hw["swap_bytes"] == 0, case
    trace = json.loads((case / DEBUG_VIEW / "trace.json").read_text())["traceEvents"]
    events = [e for e in trace if e.get("ph") == "X" and e.get("pid") == "npu-unchunked"]
    compute = sorted((e for e in events if e["tid"] in ("conv0", "conv1") and e["args"].get("outputs")),
                     key=lambda e: e["ts"])
    assert len(compute) == len(jobs) > 0 and all(e["tid"] == lane for e in compute), case
    cycles = [round(e["dur"] * FREQ_MHZ) for e in compute]
    for rec, event, count in zip(jobs, compute, cycles):
        rec.update(trace_name=event["name"], trace_cycles=count)
    write_csv(case / "compute.csv", jobs)

    def describe(keys):
        return ";".join("x".join(str(r[k]) for k in keys) for r in jobs)

    return dict(case=case.name, toolchain=f'{context["toolchain_version"]}/{context["toolchain_commit"]}',
                sim_match=True, conv0=len(jobs) if lane == "conv0" else 0,
                conv1=len(jobs) if lane == "conv1" else 0, starts=len(jobs),
                spatial=describe(("h", "w")), icb=describe(("icb",)), ocb=describe(("ocb",)),
                datapath=describe(MODE_FIELDS), task_cycles=";".join(map(str, cycles)),
                trace_cycles=sum(cycles), weight_loads=len(loads),
                weight_rdma2=sum(r["load_rdma2"] for r in loads),
                ddr_read_bytes=hw["ddr_read_bytes"], ddr_write_bytes=hw["ddr_write_bytes"],
                swap_bytes=hw["swap_bytes"],
                sdma_trace_us=round(sum(e["dur"] for e in events if e["tid"].startswith("sdma")), 6),
                teng_trace_us=round(sum(e["dur"] for e in events if e["tid"].startswith("teng")), 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with (args.root / "manifest.csv").open() as f:
        cases = {row["case"]: row for row in csv.DictReader(f)}
    with ProcessPoolExecutor(args.jobs) as pool:
        data = list(pool.map(inspect, ((args.root, row) for row in cases.values())))
    write_csv(args.root / "audit.csv", data)
    write_csv(args.root / "compute.csv", [row for name in cases for row in read_csv(args.root / name / "compute.csv")])
    print(f"Audited {len(data)} simulator outputs and {sum(r['starts'] for r in data)} CONV launches")


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    main()
