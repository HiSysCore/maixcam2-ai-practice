"""Probe Pulsar2 OCM double-buffering (ping-pong) across dense MatMul / 1x1 Conv regimes."""
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

PULSAR = os.environ.get("PULSAR2", "pulsar2")
CLEAN_ENV = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}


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


def make_conv1x1_chain(folder: Path, h, w, k, n, depth, unique_w=True, npu_mode="NPU2"):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(101)
    ports = [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, h, w, k])]
    inits = []
    nodes = []
    cur_c = k
    for i in range(depth):
        out_c = n if i == depth - 1 else (k if depth > 1 else n)
        if unique_w or i < 2:
            wt = rng.choice([-1, 1], size=(out_c, cur_c, 1, 1)).astype(np.int8)
            wname = f"w{i}"
            inits.append(numpy_helper.from_array(wt, wname))
        else:
            wname = f"w{i % 2}"
        out = "y" if i == depth - 1 else f"v{i}"
        nodes.append(helper.make_node(
            "AxQuantizedConv", [ports[-1].name, wname], [out],
            name=f"conv{i}", ksize=[1, 1], stride=[1, 1], dilation=[1, 1],
            padding=[0, 0, 0, 0], group=1, layout="NHWC",
            input_dtype="U8", input_scales=[1.0], input_zeropoints=[128],
            weight_dtype="S8", weight_scales=[1.0] * out_c,
            output_dtype="U8", output_scales=[1.0], output_zeropoints=[128],
            quant_method=0,
        ))
        ports.append(helper.make_tensor_value_info(out, TensorProto.UINT8, [1, h, w, out_c]))
        cur_c = out_c
    graph = helper.make_graph(nodes, "ax-model", [ports[0]], [ports[-1]], inits, value_info=ports[1:-1])
    model = helper.make_model(graph, producer_name="Pulsar2", ir_version=6,
                              opset_imports=[helper.make_opsetid("", 11)])
    onnx.save(model, folder / "model.onnx")
    cfg = dict(model_type="QuantAxModel", target_hardware="AX620E", npu_mode=npu_mode,
               compiler=dict(npu_perf=True))
    (folder / "config.json").write_text(json.dumps(cfg))


def make_matmul_static(folder: Path, m, k, n, npu_mode="NPU2"):
    """2D static-weight MatMul -> AxQuantizedFullyConnected."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(102)
    wt = rng.choice([-1, 1], size=(k, n)).astype(np.int8)
    inits = [numpy_helper.from_array(wt, "w0")]
    x_vi = helper.make_tensor_value_info("x", TensorProto.UINT8, [m, k])
    y_vi = helper.make_tensor_value_info("y", TensorProto.UINT8, [m, n])
    node = helper.make_node(
        "AxQuantizedMatMul", ["x", "w0"], ["y"], name="mm0",
        input0_dtype="U8", input0_scales=[1.0], input0_zeropoints=[128],
        input1_dtype="S8", input1_scales=[1.0], input1_zeropoints=[0],
        output_dtype="U8", output_scales=[1.0], output_zeropoints=[128],
        quant_method=0,
    )
    graph = helper.make_graph([node], "ax-model", [x_vi], [y_vi], inits)
    model = helper.make_model(graph, producer_name="Pulsar2", ir_version=6,
                              opset_imports=[helper.make_opsetid("", 11)])
    onnx.save(model, folder / "model.onnx")
    cfg = dict(model_type="QuantAxModel", target_hardware="AX620E", npu_mode=npu_mode,
               compiler=dict(npu_perf=True))
    (folder / "config.json").write_text(json.dumps(cfg))


def make_matmul_dynamic(folder: Path, m, k, n, npu_mode="NPU2"):
    """2D dynamic-weight MatMul (both X and W runtime inputs)."""
    folder.mkdir(parents=True, exist_ok=True)
    x_vi = helper.make_tensor_value_info("x", TensorProto.UINT8, [m, k])
    w_vi = helper.make_tensor_value_info("w", TensorProto.INT8, [k, n])
    y_vi = helper.make_tensor_value_info("y", TensorProto.UINT8, [m, n])
    node = helper.make_node(
        "AxQuantizedMatMul", ["x", "w"], ["y"], name="mm0",
        input0_dtype="U8", input0_scales=[1.0], input0_zeropoints=[128],
        input1_dtype="S8", input1_scales=[1.0], input1_zeropoints=[0],
        output_dtype="U8", output_scales=[1.0], output_zeropoints=[128],
        quant_method=0,
    )
    graph = helper.make_graph([node], "ax-model", [x_vi, w_vi], [y_vi], [])
    model = helper.make_model(graph, producer_name="Pulsar2", ir_version=6,
                              opset_imports=[helper.make_opsetid("", 11)])
    onnx.save(model, folder / "model.onnx")
    cfg = dict(model_type="QuantAxModel", target_hardware="AX620E", npu_mode=npu_mode,
               compiler=dict(npu_perf=True))
    (folder / "config.json").write_text(json.dumps(cfg))


def analyze_trace(folder: Path):
    dbg = folder / "build/compiler/debug/subgraph_npu_0/b1"
    trace = json.loads((dbg / "trace.json").read_text())["traceEvents"]
    evs = [e for e in trace if e.get("ph") == "X" and e.get("pid") == "npu-unchunked"]

    sdma_evs = [e for e in evs if e["tid"].startswith("sdma")]
    conv_evs = [e for e in evs if e["tid"] in ("conv0", "conv1") and e["args"].get("outputs")]
    teng_evs = [e for e in evs if e["tid"].startswith("teng")]

    iv_sdma = [(e["ts"], e["ts"] + e["dur"]) for e in sdma_evs]
    iv_conv = [(e["ts"], e["ts"] + e["dur"]) for e in conv_evs]
    iv_teng = [(e["ts"], e["ts"] + e["dur"]) for e in teng_evs]

    u_sdma = merge_iv(iv_sdma)
    u_conv = merge_iv(iv_conv)
    u_teng = merge_iv(iv_teng)
    u_cs = merge_iv(iv_sdma + iv_conv)
    ovlp = max(0.0, u_sdma + u_conv - u_cs)
    min_cs = min(u_sdma, u_conv)
    ovlp_pct = (ovlp / min_cs * 100.0) if min_cs > 0 else 0.0

    # Total makespan
    all_iv = [(e["ts"], e["ts"] + e["dur"]) for e in evs if e["dur"] > 0]
    span = (max(e for _, e in all_iv) - min(s for s, _ in all_iv)) if all_iv else 0.0

    # Analyze OCM buffer addresses for SDMA loads (ld) and stores (st) to detect ping-pong!
    # In trace args: outputs/inputs have strings like "name - ocm_base:[start:end]"
    ld_ocm_ranges = defaultdict(list)  # prefix -> list of (start, end)
    st_ocm_ranges = defaultdict(list)
    swap_cnt = 0
    for e in sdma_evs:
        nm = e.get("name", "")
        args_s = json.dumps(e.get("args", {}))
        if "ddr_swap" in args_s:
            swap_cnt += 1
        # Extract ocm_base:[a:b]
        outs = str(e.get("args", {}).get("outputs", ""))
        ins = str(e.get("args", {}).get("inputs", ""))
        for m in re.finditer(r"(\S+)\s*-\s*ocm_base:\[(\d+):(\d+)\]", outs):
            tag = re.sub(r"_\d+$", "", m.group(1))
            ld_ocm_ranges[tag].append((int(m.group(2)), int(m.group(3))))
        for m in re.finditer(r"(\S+)\s*-\s*ocm_base:\[(\d+):(\d+)\]", ins):
            tag = re.sub(r"_\d+$", "", m.group(1))
            st_ocm_ranges[tag].append((int(m.group(2)), int(m.group(3))))

    # Check if any SDMA load/store reuses distinct OCM address slots in ping-pong fashion!
    # Look at all SDMA ld destination addresses sorted by time
    ld_addrs = []
    for e in sorted(sdma_evs, key=lambda x: x["ts"]):
        outs = str(e.get("args", {}).get("outputs", ""))
        m = re.search(r"ocm_base:\[(\d+):(\d+)\]", outs)
        if m:
            ld_addrs.append((e["name"], int(m.group(1)), int(m.group(2)), e["ts"], e["ts"] + e["dur"]))

    # Count how many distinct OCM intervals exist for weights vs activations
    wt_slots = set()
    act_ld_slots = set()
    for nm, a, b, _, _ in ld_addrs:
        if "w" in nm or "param" in nm or "bias" in nm or "weight" in nm:
            wt_slots.add((a, b))
        else:
            act_ld_slots.add((a, b))

    # Better: check overlapping lifetimes of consecutive SDMA loads or distinct OCM bases per tensor family
    # Also check how many SDMA events overlap in time with ANY CONV event!
    sdma_ovlp_cnt = 0
    for s0, s1 in iv_sdma:
        if any(max(s0, c0) < min(s1, c1) for c0, c1 in iv_conv):
            sdma_ovlp_cnt += 1

    log_txt = (folder / "build.log").read_text()
    rm = re.search(r"│\s*R\s*│\s*DDR\s*│\s*([\d,]+)\s*│", log_txt)
    wm = re.search(r"│\s*W\s*│\s*DDR\s*│\s*([\d,]+)\s*│", log_txt)
    ddr_r = int(rm.group(1).replace(",", "")) if rm else -1
    ddr_w = int(wm.group(1).replace(",", "")) if wm else -1

    return dict(
        sdma_n=len(sdma_evs), conv_n=len(conv_evs), teng_n=len(teng_evs),
        u_sdma=u_sdma, u_conv=u_conv, u_teng=u_teng, ovlp=ovlp, ovlp_pct=ovlp_pct,
        span=span, sdma_ovlp_cnt=sdma_ovlp_cnt, swap=swap_cnt,
        ddr_r=ddr_r, ddr_w=ddr_w,
        n_ld_uniq=len({(a, b) for _, a, b, _, _ in ld_addrs}),
        n_ld_tot=len(ld_addrs),
    )


def _worker(args):
    root, name, kind, params = args
    folder = root / name
    if kind == "conv":
        make_conv1x1_chain(folder, *params)
    elif kind == "mm_static":
        make_matmul_static(folder, *params)
    elif kind == "mm_dyn":
        make_matmul_dynamic(folder, *params)
    res = subprocess.run(
        [PULSAR, "build", "--input", "model.onnx", "--config", "config.json", "--output_dir", "build"],
        cwd=folder, capture_output=True, text=True, env=CLEAN_ENV
    )
    (folder / "build.log").write_text(res.stdout + "\n" + res.stderr)
    if res.returncode != 0:
        err = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "err"
        return f"{name:32s} | BUILD FAILED: {err[:70]}"
    st = analyze_trace(folder)
    return (f"{name:32s} | sdma={st['u_sdma']:7.1f}({st['sdma_n']:3d}) conv={st['u_conv']:7.1f}({st['conv_n']:3d}) "
            f"teng={st['u_teng']:5.1f} | ovlp={st['ovlp']:7.1f} ({st['ovlp_pct']:5.1f}% of min, {st['sdma_ovlp_cnt']:3d}/{st['sdma_n']:3d} evs) "
            f"| span={st['span']:7.1f} | ld_uniq={st['n_ld_uniq']:3d}/{st['n_ld_tot']:3d} sw={st['swap']} ddr=({st['ddr_r']//1024}K,{st['ddr_w']//1024}K)")


def main():
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    cases = [
        # A. Single huge 1x1 Conv (dense MatMul M x K x N): large M streaming X & Y through OCM
        ("c1_M1024_K256_N256",       "conv", (32, 32, 256, 256, 1, True, "NPU2")),
        ("c1_M4096_K256_N256",       "conv", (64, 64, 256, 256, 1, True, "NPU2")),
        ("c1_M16384_K256_N256",      "conv", (128, 128, 256, 256, 1, True, "NPU2")),
        ("c1_M16384_K512_N512",      "conv", (128, 128, 512, 512, 1, True, "NPU2")),
        ("c1_M4096_K1024_N1024",     "conv", (64, 64, 1024, 1024, 1, True, "NPU2")),
        ("c1_M1024_K1024_N1024",     "conv", (32, 32, 1024, 1024, 1, True, "NPU2")),
        ("c1_M256_K1024_N1024",      "conv", (16, 16, 1024, 1024, 1, True, "NPU2")),
        ("c1_M64_K1024_N1024",       "conv", (8, 8, 1024, 1024, 1, True, "NPU2")),
        ("c1_M1_K1024_N1024_gemv",   "conv", (1, 1, 1024, 1024, 1, True, "NPU2")),
        # B. Same huge MatMul under NPU1 (768 KiB OCM!) vs NPU2 (2460 KiB OCM!)
        ("c1_M16384_K256_N256_npu1", "conv", (128, 128, 256, 256, 1, True, "NPU1")),
        ("c1_M4096_K1024_N1024_npu1","conv", (64, 64, 1024, 1024, 1, True, "NPU1")),
        # C. Multi-layer unique-weight MLP/1x1 chain (total weights > OCM): inter-layer & intra-layer weight streaming!
        ("chain6_M64_K512_N512_uq",  "conv", (8, 8, 512, 512, 6, True, "NPU2")),
        ("chain6_M256_K512_N512_uq", "conv", (16, 16, 512, 512, 6, True, "NPU2")),
        ("chain6_M1024_K512_N512_uq","conv", (32, 32, 512, 512, 6, True, "NPU2")),
        ("chain6_M2048_K512_N512_uq","conv", (32, 64, 512, 512, 6, True, "NPU2")),
        ("chain6_M256_K1024_N1024_uq","conv",(16, 16, 1024, 1024, 6, True, "NPU2")),
        ("chain6_M1024_K1024_N1024_uq","conv",(32, 32, 1024, 1024, 6, True, "NPU2")),
        # D. 2D MatMul static vs dynamic!
        ("mm_st_M1024_K512_N512",    "mm_static", (1024, 512, 512, "NPU2")),
        ("mm_st_M4096_K512_N512",    "mm_static", (4096, 512, 512, "NPU2")),
        ("mm_st_M1024_K1024_N1024",  "mm_static", (1024, 1024, 1024, "NPU2")),
        ("mm_dy_M1024_K512_N512",    "mm_dyn",    (1024, 512, 512, "NPU2")),
        ("mm_dy_M1024_K1024_N1024",  "mm_dyn",    (1024, 1024, 1024, "NPU2")),
        ("mm_dy_M4096_K256_N256",    "mm_dyn",    (4096, 256, 256, "NPU2")),
    ]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for line in pool.map(_worker, [(root, n, k, p) for n, k, p in cases]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
