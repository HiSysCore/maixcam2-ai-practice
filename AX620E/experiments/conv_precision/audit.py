"""Validate the exact deployed precision and simulator output of each Conv chain."""
import argparse
import csv
import gzip
import importlib.util
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ml_dtypes
import numpy as np

# Reuse the AX620E dispatcher decoder used for the previous Conv experiments.
decoder_dir = Path(__file__).resolve().parents[1]/"conv_mac"
sys.path.insert(0, str(decoder_dir))
spec = importlib.util.spec_from_file_location("conv_mac_audit",decoder_dir/"audit.py")
decoder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(decoder)
DEBUG_VIEW, conv_records, replay = decoder.DEBUG_VIEW, decoder.conv_records, decoder.replay


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def active_cycles(events):
    merged = []
    for lo,hi in sorted((e["ts"],e["ts"]+e["dur"]) for e in events):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1],hi)
        else:
            merged.append([lo,hi])
    return round(800*sum(hi-lo for lo,hi in merged))


def check_result(raw, want, out_type, mode):
    if out_type in ("S4","U4"):
        a = np.frombuffer(raw,dtype=np.uint8)
        values = np.stack([a&15,a>>4],axis=1).reshape(-1).astype(np.int32)
        if out_type == "S4":
            values = (values^8)-8
    else:
        types = {"S8":np.int8,"U8":np.uint8,"FP32":np.float32,"BF16":ml_dtypes.bfloat16}
        values = np.frombuffer(raw,dtype=types[out_type])
    values = values.astype(np.float64).reshape(want.shape)
    err = values-want
    peak = np.abs(err).max()
    refnorm = np.linalg.norm(want)
    rel = np.linalg.norm(err)/refnorm if refnorm else float("inf")
    if out_type == "BF16":
        # TENG reduction/rounding may not exactly match NumPy dot followed by
        # round-to-nearest BF16 at each layer; cap the complete-chain L2 error.
        ok = np.isfinite(values).all() and rel < .12
    elif out_type == "FP32":
        ok = np.isfinite(values).all() and rel < 1e-5
    elif mode == "u8_u8_high":
        # This control has many near/tie cases after requantization. A one
        # LSB tolerance is only against NumPy, not against the simulator.
        ok = peak <= 1 and rel < 0.001
    else:
        ok = peak == 0
    return values, float(peak), float(rel), bool(ok)


def audit_case(arg):
    case, m = arg
    context = json.loads((case/"build/build_context.json").read_text())
    trace = json.loads((case/DEBUG_VIEW/"trace.json").read_text())["traceEvents"]
    profile = read_csv(case/DEBUG_VIEW/"op_profile.csv")
    typed = [r for r in profile if r["type"] in ("AxConv","AxQuantizedConv")]
    depth = int(m["depth"])

    def layers(names):
        return {int(a.group(1)) for n in names if (a := re.match(r"conv(\d+)(?:_|$)",n))}

    assert layers(r["op"] for r in typed) == set(range(depth)), case
    for r in typed:
        assert f"Tensor({m['act']}," in r["inputs"], (case,r)
        assert f"Tensor({m['output']}," in r["outputs"], (case,r)
        assert re.search(r"'w': \{'shape': .*?, 'dtype': '"+m["weight"]+r"'\}",r["attrs"]), (case,r)
    subgraph, = context["subgraphs"]
    macs = int(m["h"])*int(m["w"])*int(m["c"])**2*depth
    assert subgraph["type"] == "NPU" and subgraph["macs"] == context["macs"], case
    ev = [e for e in trace if e.get("pid")=="npu-unchunked" and e.get("ph")=="X" and e["args"].get("outputs")]
    conv = [e for e in ev if e["tid"] in ("conv0","conv1")]
    teng_conv = [e for e in ev if e["tid"]=="teng0" and re.match(r"conv\d+(?:_|$)",e["name"])]
    assert layers(e["name"] for e in conv+teng_conv) == set(range(depth)), case
    try:
        y, log = replay(case)
        check, _ = replay(case,"check")
    except Exception as e:
        raise RuntimeError(f"{case}: {type(e).__name__}: {e}") from None
    with gzip.open(case/"dispatch.log.gz","wt") as f:
        f.write(log)
    decoded = conv_records(case,log)
    compute = [r for r in decoded if r["compute"]]
    assert len(compute) == len(conv), case
    if decoded:
        write_csv(case/"launches.csv",decoded)
    if compute:
        assert not teng_conv
        bitmode = {"U8":2,"S8":2,"U4":1,"S4":1}
        for r in compute:
            assert r["act_mode"] == bitmode[m["act"]] and r["weight_mode"] == bitmode[m["weight"]], (case,r)
            assert r["act_signed"] == int(m["act"].startswith("S")) and r["weight_signed"] == int(m["weight"].startswith("S")), (case,r)
            assert r["sparsity_en"] == 0, (case,r)
    else:
        assert teng_conv and m["act"] in ("BF16","FP32"), case
        assert re.search(r"to teng0\.\d+->",log) and "cfg.teng.teng_core.start_cfg.compute_start = 1" in log, case
        assert "fma_float_cfg.mult_en = 1" in log and "fma_float_cfg.reduce_en = 1" in log, case
        assert all(re.search(r"\(1, 1, 1, \d+, \d+\)_FP32_\d+",e["args"]["inputs"]) for e in teng_conv), case
    stats = []
    for array, reference, filename in ((y,"reference.npy","sim_y.bin"),(check,"check_reference.npy","sim_check_y.bin")):
        raw = array.tobytes()
        (case/filename).write_bytes(raw)
        stats.append(check_result(raw,np.load(case/reference),m.get("io_output",m["output"]),m["mode"]))
    assert not np.array_equal(stats[0][0],stats[1][0]), case
    hw = subgraph["npu_graph_info"]
    row = dict(**m, execution_weight=m["weight"] if compute else "FP32",
               macs=macs, compiler_macs=context["macs"], engine="CONV" if compute else "TENG",
               conv0=sum(r["lane"]=="conv0" for r in compute), conv1=sum(r["lane"]=="conv1" for r in compute),
               teng_conv_jobs=len(teng_conv), other_teng_jobs=sum(e["tid"]=="teng0" for e in ev)-len(teng_conv),
               conv_lane_cycles=round(sum(e["dur"] for e in conv)*800), conv_active_cycles=active_cycles(conv),
               teng_conv_cycles=round(sum(e["dur"] for e in teng_conv)*800),
               act_modes=";".join(map(str,sorted({r["act_mode"] for r in compute}))),
               weight_modes=";".join(map(str,sorted({r["weight_mode"] for r in compute}))),
               ddr_read_bytes=hw["ddr_read_bytes"], ddr_write_bytes=hw["ddr_write_bytes"], swap_bytes=hw["swap_bytes"],
               sim_max_abs=max(s[1] for s in stats), sim_rel_l2=max(s[2] for s in stats), numerical_check=all(s[3] for s in stats))
    print(case.name, row["engine"], row["act_modes"], row["weight_modes"], row["sim_max_abs"],row["sim_rel_l2"],row["numerical_check"],flush=True)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--compiled-only",action="store_true")
    p.add_argument("--skip",nargs="*",default=[])
    args = p.parse_args()
    cases = [(args.root/m["case"],m) for m in read_csv(args.root/"manifest.csv") if m["mode"] not in args.skip]
    if args.compiled_only:
        cases = [(d,m) for d,m in cases if (d/"build/compiled.axmodel").is_file() and m["mode"] != "u8_s4_carrier8"]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(audit_case,cases))
    write_csv(args.root/"audit.csv",rows)
