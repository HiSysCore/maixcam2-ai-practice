"""Audit all compiled axmodels: simulator byte-exactness, .neu headers, microcode launches, trace overlap, and DDR traffic."""
import argparse
import contextlib
import csv
import json
import re
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
from axnn.backend.ax620e.dot_neu_utils import parse_dot_neu
from axnn.backend.ax620e.simulator import SimulateOption, simulate_assembled_dispatcher

DEBUG_VIEW = "build/compiler/debug/subgraph_npu_0/b1"


def merge_intervals(iv):
    if not iv:
        return 0.0
    iv = sorted(iv)
    total = 0.0
    s, e = iv[0]
    for ns, ne in iv[1:]:
        if ns <= e:
            e = max(e, ne)
        else:
            total += e - s
            s, e = ns, ne
    return total + (e - s)


def parse_ddr_from_build_log(log_text: str):
    r_m = re.search(r"│\s*R\s*│\s*DDR\s*│\s*([\d,]+)\s*│", log_text)
    w_m = re.search(r"│\s*W\s*│\s*DDR\s*│\s*([\d,]+)\s*│", log_text)
    r_b = int(r_m.group(1).replace(",", "")) if r_m else -1
    w_b = int(w_m.group(1).replace(",", "")) if w_m else -1
    return r_b, w_b


def audit_one(args):
    root, row = args
    cid = row["case"]
    folder = root / cid
    model = onnx.load(folder / "build/compiled.axmodel")
    tensors = {t.name: t.raw_data for t in model.graph.initializer}
    neu, = [v for k, v in tensors.items() if k.endswith("_neu")]
    graph = parse_dot_neu(neu)

    inputs = {}
    for nm, spec in graph.io_specs.items():
        if spec.type.name != "INPUT" or nm.startswith("~"):
            continue
        if nm == "params":
            buf = tensors["npu_params"]
        elif nm.endswith("_offset"):
            buf = bytes(spec.size)
        else:
            buf = (folder / "input" / (nm + ".bin")).read_bytes()
        assert len(buf) == spec.size, (cid, nm, len(buf), spec.size)
        inputs[nm] = buf

    with tempfile.TemporaryFile(mode="w+") as stream:
        with contextlib.redirect_stdout(stream):
            result = simulate_assembled_dispatcher(graph, inputs, SimulateOption(debug_cfg=True))
        stream.seek(0)
        log = stream.read()

    sim_bytes = np.asarray(result.outputs["y"]).tobytes()
    ref_bytes = (folder / "reference.bin").read_bytes()
    assert sim_bytes == ref_bytes, f"Simulator mismatch on {cid}!"

    c0_mc = 0
    c1_mc = 0
    tiles = Counter()
    act_modes = set()
    wt_modes = set()
    wt_loads = 0
    wt_rdma2 = 0

    for _, lane, _, cfg in re.findall(r"PUSH CFG \[(\d+) *\] to (conv[01])\.(\d+)->\n(.*?)(?=-> PUSH CFG|\Z)", log, re.S):
        regs = dict((k, int(v)) for k, v in re.findall(r"cfg\.conv\.conv_core\.([\w.]+) = (\d+)", cfg))
        calc = regs.get("start_cfg.compute_start", 0)
        load = regs.get("start_cfg.load_start", 0)
        if load and regs.get("load_cfg.load_weight_en", 0):
            wt_loads += 1
            wt_rdma2 += (regs.get("load_cfg.rdma2_cycle_m1", 0) + 1) * regs.get("load_cfg.rdma2_cycle_en", 0)
        if calc:
            if lane == "conv0":
                c0_mc += 1
            else:
                c1_mc += 1
            h = regs.get("layer_cfg.ofm_height_m1", 0) + 1
            w = regs.get("layer_cfg.ofm_width_m1", 0) + 1
            icb = regs.get("layer_cfg.ifm_icb_m1", 0) + 1
            ocb = regs.get("layer_cfg.ofm_ocb_m1", 0) + 1
            kh = regs.get("layer_cfg.kernel_height_m1", 0) + 1
            kw = regs.get("layer_cfg.kernel_width_m1", 0) + 1
            tiles[f"{h}x{w}x{icb}x{ocb}x{kh}x{kw}"] += 1
            act_modes.add(regs.get("layer_cfg.ifm_bit_width_mode", -1))
            wt_modes.add(regs.get("layer_cfg.weight_bit_width_mode", -1))

    mode = row["mode"]
    if mode == "conv0_only":
        assert c0_mc > 0 and c1_mc == 0, (cid, c0_mc, c1_mc)
    elif mode == "conv1_only":
        assert c1_mc > 0 and c0_mc == 0, (cid, c0_mc, c1_mc)
    else:
        assert c0_mc > 0 and c1_mc > 0, (cid, c0_mc, c1_mc)

    # Trace inspection
    trace = json.loads((folder / DEBUG_VIEW / "trace.json").read_text())["traceEvents"]
    evs = [e for e in trace if e.get("ph") == "X" and e.get("pid") == "npu-unchunked"]
    tc0 = [e for e in evs if e["tid"] == "conv0" and e["args"].get("outputs")]
    tc1 = [e for e in evs if e["tid"] == "conv1" and e["args"].get("outputs")]
    iv0 = [(e["ts"], e["ts"] + e["dur"]) for e in tc0]
    iv1 = [(e["ts"], e["ts"] + e["dur"]) for e in tc1]
    u0, u1 = merge_intervals(iv0), merge_intervals(iv1)
    u_all = merge_intervals(iv0 + iv1)
    ovlp = max(0.0, u0 + u1 - u_all)
    swap = sum(1 for e in evs if "ddr_swap" in json.dumps(e.get("args", {})))

    if mode in ("conv0_only", "conv1_only"):
        assert ovlp < 1e-6, (cid, ovlp)

    ddr_r, ddr_w = parse_ddr_from_build_log((folder / "build.log").read_text())

    # .neu metadata
    vnpu = getattr(graph, "vnpu_type", None)
    rt = getattr(graph, "runtime_spec", None)
    rt_info = str(rt) if rt is not None else ""

    out = dict(row)
    out.update(dict(
        sim_match=True,
        mc_conv0=c0_mc,
        mc_conv1=c1_mc,
        trace_conv0_us=round(u0, 4),
        trace_conv1_us=round(u1, 4),
        trace_union_us=round(u_all, 4),
        trace_overlap_us=round(ovlp, 4),
        tiles=";".join(f"{k}:{v}" for k, v in sorted(tiles.items())),
        act_modes=",".join(map(str, sorted(act_modes))),
        wt_modes=",".join(map(str, sorted(wt_modes))),
        wt_loads=wt_loads,
        wt_rdma2=wt_rdma2,
        ddr_read_bytes=ddr_r,
        ddr_write_bytes=ddr_w,
        swap_events=swap,
        vnpu=str(vnpu),
    ))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        audited = list(pool.map(audit_one, [(root, r) for r in rows]))
    with (root / "audit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(audited[0]))
        writer.writeheader()
        writer.writerows(audited)
    for r in audited:
        print(f"{r['case']:38s} | mc({r['mc_conv0']:3d},{r['mc_conv1']:3d}) "
              f"tr(u0={r['trace_conv0_us']:6.1f},u1={r['trace_conv1_us']:6.1f},un={r['trace_union_us']:6.1f},ov={r['trace_overlap_us']:6.1f}) "
              f"ddr=({r['ddr_read_bytes']},{r['ddr_write_bytes']}) sw={r['swap_events']} | {r['tiles']}")


if __name__ == "__main__":
    main()
