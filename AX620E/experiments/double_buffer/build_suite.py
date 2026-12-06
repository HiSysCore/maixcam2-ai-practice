"""Build and audit the MaixCAM2 OCM double-buffering verification suite."""
import argparse
import contextlib
import csv
import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

PULSAR_CLI = os.environ.get("PULSAR2", "pulsar2")
PULSAR_PY = os.environ.get(
    "PULSAR_PY",
    str(Path(__file__).resolve().parents[3] / "maixcam2-qwen35-2b/qwen-2b-inference/compiler/pulsar-python"),
)
CLEAN_ENV = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}


def make_conv1x1(folder: Path, h, w, k, n, depth=1, unique_w=True, npu_mode="NPU2"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "input").mkdir(exist_ok=True)
    rng_x = np.random.default_rng(623)
    x_s = rng_x.integers(-2, 3, (1, h, w, k), dtype=np.int32)

    weights = []
    n_w = depth if unique_w else min(2, depth)
    for i in range(n_w):
        out_c = n if (depth == 1 or i == depth - 1) else k
        wt = np.random.default_rng(800 + i).choice([-1, 1], size=(out_c, k, 1, 1)).astype(np.int32)
        weights.append(wt)

    inits = [numpy_helper.from_array(wt.astype(np.int8), f"w{i}") for i, wt in enumerate(weights)]
    ports = [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, h, w, k])]
    nodes = []
    ref = x_s.copy()
    for i in range(depth):
        out_c = n if i == depth - 1 else k
        w_idx = i if unique_w else (i % 2)
        out = "y" if i == depth - 1 else f"v{i}"
        nodes.append(helper.make_node(
            "AxQuantizedConv", [ports[-1].name, f"w{w_idx}"], [out],
            name=f"conv{i}", ksize=[1, 1], stride=[1, 1], dilation=[1, 1],
            padding=[0, 0, 0, 0], group=1, layout="NHWC",
            input_dtype="U8", input_scales=[1.0], input_zeropoints=[128],
            weight_dtype="S8", weight_scales=[1.0] * out_c,
            output_dtype="U8", output_scales=[1.0], output_zeropoints=[128],
            quant_method=0,
        ))
        ports.append(helper.make_tensor_value_info(out, TensorProto.UINT8, [1, h, w, out_c]))
        wt = weights[w_idx][:, :, 0, 0]
        ref = np.clip(ref @ wt.T + 128, 0, 255) - 128

    assert ref.min() < ref.max(), folder.name
    graph = helper.make_graph(nodes, "ax-model", [ports[0]], [ports[-1]], inits, value_info=ports[1:-1])
    model = helper.make_model(graph, producer_name="Pulsar2", ir_version=6,
                              opset_imports=[helper.make_opsetid("", 11)])
    onnx.save(model, folder / "model.onnx")
    cfg = dict(model_type="QuantAxModel", target_hardware="AX620E", npu_mode=npu_mode,
               compiler=dict(npu_perf=True))
    (folder / "config.json").write_text(json.dumps(cfg))
    (x_s + 128).astype(np.uint8).tofile(folder / "input/x.bin")
    (ref + 128).astype(np.uint8).tofile(folder / "reference.bin")


def make_pure_ddr_add(folder: Path, h, w, c):
    """Pure DDR streaming control: AxTranspose on [1, H*W, C] -> [1, C, H*W] (same R+W DDR bytes, zero CONV)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "input").mkdir(exist_ok=True)
    x = np.random.default_rng(623).integers(10, 200, (1, h * w, c), dtype=np.uint8)
    x_vi = helper.make_tensor_value_info("x", TensorProto.UINT8, [1, h * w, c])
    y_vi = helper.make_tensor_value_info("y", TensorProto.UINT8, [1, c, h * w])
    node = helper.make_node("AxTranspose", ["x"], ["y"], name="tr0", perm=[0, 2, 1])
    ref = np.ascontiguousarray(np.transpose(x, (0, 2, 1)))
    graph = helper.make_graph([node], "ax-model", [x_vi], [y_vi], [])
    model = helper.make_model(graph, producer_name="Pulsar2", ir_version=6,
                              opset_imports=[helper.make_opsetid("", 11)])
    onnx.save(model, folder / "model.onnx")
    cfg = dict(model_type="QuantAxModel", target_hardware="AX620E", npu_mode="NPU2",
               compiler=dict(npu_perf=True))
    (folder / "config.json").write_text(json.dumps(cfg))
    x.tofile(folder / "input/x.bin")
    ref.tofile(folder / "reference.bin")


def compile_ocm_worker(folder_str: str, ocm_bytes: int):
    from axnn.backend.ax620e import spec
    main_py = str(Path(os.environ["QWEN35_PULSAR2_PACKAGE"]).expanduser().resolve()
                  / "pulsar2/axnn/yamain/main.py")
    folder = Path(folder_str)
    orig = spec.envs["VERIF_2VNPU"]
    spec.envs["VERIF_2VNPU"] = spec.Env(
        memory_bases=orig.memory_bases,
        memory_limits={spec.MemoryType.OCM: ocm_bytes, spec.MemoryType.DDR: orig.memory_limits[spec.MemoryType.DDR]},
        eu_list=orig.eu_list,
        ddr_bandwidth_limit=orig.ddr_bandwidth_limit,
        vnpu_type=orig.vnpu_type,
        npu_core_num=orig.npu_core_num,
    )
    sys.argv = [main_py, "build", "--input", str(folder / "model.onnx"),
                "--config", str(folder / "config.json"), "--output_dir", str(folder / "build")]
    os.chdir(folder)
    try:
        runpy.run_path(main_py, run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            raise


def merge_iv(iv):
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


def build_and_audit_one(args):
    root, item = args
    cid = item["case"]
    folder = root / cid
    kind = item["kind"]
    if not (folder / "build/compiled.axmodel").exists():
        if kind == "conv":
            make_conv1x1(folder, item["h"], item["w"], item["k"], item["n"],
                         item["depth"], item["unique_w"], item["npu_mode"])
        elif kind == "add":
            make_pure_ddr_add(folder, item["h"], item["w"], item["k"])

        ocm_b = item.get("ocm_bytes")
        if ocm_b is None:
            cmd = [PULSAR_CLI, "build", "--input", "model.onnx", "--config", "config.json", "--output_dir", "build"]
        else:
            cmd = [PULSAR_PY, str(Path(__file__).resolve()), "--compile-ocm", str(folder), "--ocm-bytes", str(ocm_b)]
        res = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, env=CLEAN_ENV)
        (folder / "build.log").write_text(res.stdout + "\n" + res.stderr)
        if res.returncode != 0 or not (folder / "build/compiled.axmodel").exists():
            raise RuntimeError(f"Build failed for {cid}:\n{res.stderr[-500:]}")

    # Simulator verify
    from axnn.backend.ax620e.dot_neu_utils import parse_dot_neu
    from axnn.backend.ax620e.simulator import SimulateOption, simulate_assembled_dispatcher
    model = onnx.load(folder / "build/compiled.axmodel")
    tensors = {t.name: t.raw_data for t in model.graph.initializer}
    neu, = [v for k, v in tensors.items() if k.endswith("_neu")]
    graph = parse_dot_neu(neu)
    inputs = {}
    for nm, sp in graph.io_specs.items():
        if sp.type.name != "INPUT" or nm.startswith("~"):
            continue
        if nm == "params":
            buf = tensors["npu_params"]
        elif nm.endswith("_offset"):
            buf = bytes(sp.size)
        else:
            buf = (folder / "input" / (nm + ".bin")).read_bytes()
        assert len(buf) == sp.size, (cid, nm, len(buf), sp.size)
        inputs[nm] = buf
    with tempfile.TemporaryFile(mode="w+") as stream:
        with contextlib.redirect_stdout(stream):
            sim = simulate_assembled_dispatcher(graph, inputs, SimulateOption(debug_cfg=False))
    assert np.asarray(sim.outputs["y"]).tobytes() == (folder / "reference.bin").read_bytes(), f"Sim mismatch: {cid}"

    # Trace stats + OCM slots
    dbg = folder / "build/compiler/debug/subgraph_npu_0/b1"
    tr = json.loads((dbg / "trace.json").read_text())["traceEvents"]
    evs = [e for e in tr if e.get("ph") == "X" and e.get("pid") == "npu-unchunked"]
    sdma = sorted([e for e in evs if e["tid"].startswith("sdma")], key=lambda e: e["ts"])
    conv = sorted([e for e in evs if e["tid"] in ("conv0", "conv1") and e["args"].get("outputs")], key=lambda e: e["ts"])
    teng = sorted([e for e in evs if e["tid"].startswith("teng")], key=lambda e: e["ts"])
    iv_s = [(e["ts"], e["ts"] + e["dur"]) for e in sdma]
    iv_c = [(e["ts"], e["ts"] + e["dur"]) for e in conv]
    iv_t = [(e["ts"], e["ts"] + e["dur"]) for e in teng]
    u_s, u_c, u_t = merge_iv(iv_s), merge_iv(iv_c), merge_iv(iv_t)
    ovlp = max(0.0, u_s + u_c - merge_iv(iv_s + iv_c))
    ovlp_pct = (ovlp / min(u_s, u_c) * 100.0) if min(u_s, u_c) > 0 else 0.0
    all_iv = [(e["ts"], e["ts"] + e["dur"]) for e in evs if e["dur"] > 0]
    span = (max(b for _, b in all_iv) - min(a for a, _ in all_iv)) if all_iv else 0.0

    x_slots, w_slots, y_slots = [], [], []
    swap_n = 0
    for e in sdma:
        nm = e["name"]
        outs = str(e["args"].get("outputs", ""))
        ins = str(e["args"].get("inputs", ""))
        if "ddr_swap" in outs or "ddr_swap" in ins:
            swap_n += 1
        if nm.startswith("ld:xxh128") or "params" in ins:
            m = re.search(r"ocm_base:\[(\d+):(\d+)\]", outs)
            if m:
                w_slots.append((int(m.group(1)), int(m.group(2))))
        elif nm.startswith("ld:"):
            m = re.search(r"ocm_base:\[(\d+):(\d+)\]", outs)
            if m:
                x_slots.append((int(m.group(1)), int(m.group(2))))
        elif nm.startswith("st:"):
            m = re.search(r"ocm_base:\[(\d+):(\d+)\]", ins)
            if m:
                y_slots.append((int(m.group(1)), int(m.group(2))))

    def slot_str(seq):
        col = []
        for s in seq:
            if not col or col[-1] != s:
                col.append(s)
        u = len(set(col))
        return f"{u}/{len(col)}{'*' if len(col) > u else ''}"

    log_txt = (folder / "build.log").read_text()
    rm = re.search(r"│\s*R\s*│\s*DDR\s*│\s*([\d,]+)\s*│", log_txt)
    wm = re.search(r"│\s*W\s*│\s*DDR\s*│\s*([\d,]+)\s*│", log_txt)
    ddr_r = int(rm.group(1).replace(",", "")) if rm else -1
    ddr_w = int(wm.group(1).replace(",", "")) if wm else -1

    row = dict(item)
    row.update(dict(
        sim_match=True,
        trace_sdma_us=round(u_s, 2),
        trace_conv_us=round(u_c, 2),
        trace_teng_us=round(u_t, 2),
        trace_ovlp_us=round(ovlp, 2),
        trace_ovlp_pct=round(ovlp_pct, 1),
        trace_span_us=round(span, 2),
        x_slots=slot_str(x_slots),
        w_slots=slot_str(w_slots),
        y_slots=slot_str(y_slots),
        swap_events=swap_n,
        ddr_read_bytes=ddr_r,
        ddr_write_bytes=ddr_w,
    ))
    return row


def main():
    if len(sys.argv) >= 5 and sys.argv[1] == "--compile-ocm":
        compile_ocm_worker(sys.argv[2], int(sys.argv[4]))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    items = [
        # Family 1: Activation-streaming 3-way decomposition (M=16384, K=512, N=512 -> 4.295 GMAC, 16.25 MiB DDR)
        dict(case="act_mm_16384x512",      family="act_stream", kind="conv", h=128, w=128, k=512, n=512, depth=1,  unique_w=True,  npu_mode="NPU2", ocm_bytes=None),
        dict(case="act_ddr_only_16384x512",family="act_stream", kind="add",  h=128, w=128, k=512, n=512, depth=1,  unique_w=True,  npu_mode="NPU2", ocm_bytes=None),
        # Compute-only control for 4.295 GMAC: 32 layers of 8x64x512x512 (reused w0,w1 -> 0 extra DDR in d34-d2 = 32*512*512*512 = 4.295 GMAC EXACTLY!)
        dict(case="act_conv_only_d2",      family="act_stream", kind="conv", h=8,   w=64,  k=512, n=512, depth=2,  unique_w=False, npu_mode="NPU2", ocm_bytes=None),
        dict(case="act_conv_only_d34",     family="act_stream", kind="conv", h=8,   w=64,  k=512, n=512, depth=34, unique_w=False, npu_mode="NPU2", ocm_bytes=None),

        # Family 2: Weight-streaming 6-layer delta (M=256, K=1024, N=1024: d8-d2 = 6 extra layers = 1.611 GMAC)
        # Reused w0,w1 -> 0 extra DDR! Unique w -> +6.00 MiB extra DDR weight reads!
        dict(case="wt_reused_d2",          family="wt_stream",  kind="conv", h=16,  w=16,  k=1024, n=1024, depth=2, unique_w=False, npu_mode="NPU2", ocm_bytes=None),
        dict(case="wt_reused_d8",          family="wt_stream",  kind="conv", h=16,  w=16,  k=1024, n=1024, depth=8, unique_w=False, npu_mode="NPU2", ocm_bytes=None),
        dict(case="wt_unique_d2",          family="wt_stream",  kind="conv", h=16,  w=16,  k=1024, n=1024, depth=2, unique_w=True,  npu_mode="NPU2", ocm_bytes=None),
        dict(case="wt_unique_d8",          family="wt_stream",  kind="conv", h=16,  w=16,  k=1024, n=1024, depth=8, unique_w=True,  npu_mode="NPU2", ocm_bytes=None),
        # Pure 6 MiB DDR read/write reference (3 MiB R + 3 MiB W = 6 MiB total DDR -> ~970 us)
        dict(case="wt_ddr_6mib_ref",       family="wt_stream",  kind="add",  h=64,  w=48,  k=1024, n=1024, depth=1, unique_w=True,  npu_mode="NPU2", ocm_bytes=None),

        # Family 3: OCM Squeeze Ladder on balanced M=4096, K=512, N=512 (2460K -> 1024K -> 512K [2-slot!] -> 320K [cliff!] -> 224K)
        dict(case="sqz_ocm2460k",          family="ocm_squeeze",kind="conv", h=64,  w=64,  k=512, n=512, depth=1,  unique_w=True,  npu_mode="NPU2", ocm_bytes=2460*1024),
        dict(case="sqz_ocm1024k",          family="ocm_squeeze",kind="conv", h=64,  w=64,  k=512, n=512, depth=1,  unique_w=True,  npu_mode="NPU2", ocm_bytes=1024*1024),
        dict(case="sqz_ocm512k",           family="ocm_squeeze",kind="conv", h=64,  w=64,  k=512, n=512, depth=1,  unique_w=True,  npu_mode="NPU2", ocm_bytes=512*1024),
        dict(case="sqz_ocm320k",           family="ocm_squeeze",kind="conv", h=64,  w=64,  k=512, n=512, depth=1,  unique_w=True,  npu_mode="NPU2", ocm_bytes=320*1024),
        dict(case="sqz_ocm224k",           family="ocm_squeeze",kind="conv", h=64,  w=64,  k=512, n=512, depth=1,  unique_w=True,  npu_mode="NPU2", ocm_bytes=224*1024),

        # Family 4: Stock NPU2 vs NPU1 on K=1024 (M=4096) & Split-K K=2048 (M=1024)
        dict(case="stock_npu2_4096x1024",  family="splitk_ocm", kind="conv", h=64,  w=64,  k=1024, n=1024, depth=1, unique_w=True,  npu_mode="NPU2", ocm_bytes=None),
        dict(case="stock_npu1_4096x1024",  family="splitk_ocm", kind="conv", h=64,  w=64,  k=1024, n=1024, depth=1, unique_w=True,  npu_mode="NPU1", ocm_bytes=None),
        dict(case="splitk_1024x2048x1024", family="splitk_ocm", kind="conv", h=32,  w=32,  k=2048, n=1024, depth=1, unique_w=True,  npu_mode="NPU2", ocm_bytes=None),
        dict(case="small_256x64x64",       family="splitk_ocm", kind="conv", h=16,  w=16,  k=64,   n=64,   depth=1, unique_w=True,  npu_mode="NPU2", ocm_bytes=None),
    ]

    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        audited = list(pool.map(build_and_audit_one, [(root, it) for it in items]))

    with (root / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audited[0]))
        w.writeheader()
        w.writerows(audited)

    groups = {}
    for r in audited:
        groups.setdefault(r["family"], []).append(r["case"])
    (root / "groups.txt").write_text("\n".join(f"{fam} {' '.join(cs)}" for fam, cs in groups.items()) + "\n")

    for r in audited:
        print(f"{r['case']:25s} | s={r['trace_sdma_us']:6.1f} c={r['trace_conv_us']:6.1f} "
              f"ov={r['trace_ovlp_us']:6.1f}({r['trace_ovlp_pct']:5.1f}%) sp={r['trace_span_us']:6.1f} | "
              f"X={r['x_slots']:8s} W={r['w_slots']:8s} Y={r['y_slots']:8s} sw={r['swap_events']:2d} "
              f"ddr=({r['ddr_read_bytes']//1024}K,{r['ddr_write_bytes']//1024}K)")


if __name__ == "__main__":
    main()
