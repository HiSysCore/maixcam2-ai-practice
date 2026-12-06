"""Probe when Pulsar2 DOES and DOES NOT build OCM double-buffering (X/W/Y slots + SDMA-CONV overlap)."""
import io
import json
import os
import re
import runpy
import subprocess
import sys
import tarfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

PULSAR = os.environ.get("PULSAR2", "pulsar2")
PULSAR_PY = os.environ.get(
    "PULSAR_PY",
    str(Path(__file__).resolve().parents[3] / "maixcam2-qwen35-2b/qwen-2b-inference/compiler/pulsar-python"),
)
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


def analyze_ocm_pingpong(folder: Path):
    dbg = folder / "build/compiler/debug/subgraph_npu_0/b1"
    trace = json.loads((dbg / "trace.json").read_text())["traceEvents"]
    evs = [e for e in trace if e.get("ph") == "X" and e.get("pid") == "npu-unchunked"]
    sdma = sorted([e for e in evs if e["tid"].startswith("sdma")], key=lambda e: e["ts"])
    conv = sorted([e for e in evs if e["tid"] in ("conv0", "conv1") and e["args"].get("outputs")], key=lambda e: e["ts"])
    teng = sorted([e for e in evs if e["tid"].startswith("teng")], key=lambda e: e["ts"])

    iv_s = [(e["ts"], e["ts"] + e["dur"]) for e in sdma]
    iv_c = [(e["ts"], e["ts"] + e["dur"]) for e in conv]
    iv_t = [(e["ts"], e["ts"] + e["dur"]) for e in teng]
    u_s, u_c, u_t = merge_iv(iv_s), merge_iv(iv_c), merge_iv(iv_t)
    u_sc = merge_iv(iv_s + iv_c)
    ovlp = max(0.0, u_s + u_c - u_sc)
    ovlp_pct = (ovlp / min(u_s, u_c) * 100.0) if min(u_s, u_c) > 0 else 0.0
    all_iv = [(e["ts"], e["ts"] + e["dur"]) for e in evs if e["dur"] > 0]
    span = (max(b for _, b in all_iv) - min(a for a, _ in all_iv)) if all_iv else 0.0

    # Separate X loads, W loads, Y stores, and ddr_swap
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

    def slot_stats(seq):
        collapsed = []
        for s in seq:
            if not collapsed or collapsed[-1] != s:
                collapsed.append(s)
        uniq = len(set(collapsed))
        # Check if any slot is reused (sign of ping-pong / ring buffer)
        reused = len(collapsed) > uniq
        return len(collapsed), uniq, reused

    xn, xu, xr = slot_stats(x_slots)
    wn, wu, wr = slot_stats(w_slots)
    yn, yu, yr = slot_stats(y_slots)

    log_txt = (folder / "build.log").read_text()
    rm = re.search(r"│\s*R\s*│\s*DDR\s*│\s*([\d,]+)\s*│", log_txt)
    wm = re.search(r"│\s*W\s*│\s*DDR\s*│\s*([\d,]+)\s*│", log_txt)
    ddr_r = int(rm.group(1).replace(",", "")) if rm else -1
    ddr_w = int(wm.group(1).replace(",", "")) if wm else -1

    return dict(
        u_s=u_s, u_c=u_c, u_t=u_t, ovlp=ovlp, ovlp_pct=ovlp_pct, span=span,
        x_str=f"{xu}/{xn}{'*' if xr else ''}",
        w_str=f"{wu}/{wn}{'*' if wr else ''}",
        y_str=f"{yu}/{yn}{'*' if yr else ''}",
        swap=swap_n, ddr_r=ddr_r, ddr_w=ddr_w,
    )


def make_conv1x1(folder: Path, h, w, k, n, depth=1, unique_w=True, npu_mode="NPU2", reshape_mid=False):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(202)
    ports = [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, h, w, k])]
    inits, nodes = [], []
    cur_c = k
    for i in range(depth):
        out_c = n if i == depth - 1 else k
        if unique_w or i < 2:
            wt = rng.choice([-1, 1], size=(out_c, cur_c, 1, 1)).astype(np.int8)
            wname = f"w{i}"
            inits.append(numpy_helper.from_array(wt, wname))
        else:
            wname = f"w{i % 2}"
        out = "y" if i == depth - 1 else f"v{i}"
        in_name = ports[-1].name
        nodes.append(helper.make_node(
            "AxQuantizedConv", [in_name, wname], [out],
            name=f"conv{i}", ksize=[1, 1], stride=[1, 1], dilation=[1, 1],
            padding=[0, 0, 0, 0], group=1, layout="NHWC",
            input_dtype="U8", input_scales=[1.0], input_zeropoints=[128],
            weight_dtype="S8", weight_scales=[1.0] * out_c,
            output_dtype="U8", output_scales=[1.0], output_zeropoints=[128],
            quant_method=0,
        ))
        ports.append(helper.make_tensor_value_info(out, TensorProto.UINT8, [1, h, w, out_c]))
        if reshape_mid and i < depth - 1:
            r1 = f"r1_{i}"
            r2 = f"r2_{i}"
            sh1 = numpy_helper.from_array(np.array([1, h * w, out_c], dtype=np.int64), f"sh1_{i}")
            sh2 = numpy_helper.from_array(np.array([1, h, w, out_c], dtype=np.int64), f"sh2_{i}")
            inits.extend([sh1, sh2])
            nodes.append(helper.make_node("Reshape", [out, f"sh1_{i}"], [r1], name=f"rs1_{i}"))
            ports.append(helper.make_tensor_value_info(r1, TensorProto.UINT8, [1, h * w, out_c]))
            nodes.append(helper.make_node("Reshape", [r1, f"sh2_{i}"], [r2], name=f"rs2_{i}"))
            ports.append(helper.make_tensor_value_info(r2, TensorProto.UINT8, [1, h, w, out_c]))
        cur_c = out_c
    graph = helper.make_graph(nodes, "ax-model", [ports[0]], [ports[-1]], inits, value_info=ports[1:-1])
    model = helper.make_model(graph, producer_name="Pulsar2", ir_version=6,
                              opset_imports=[helper.make_opsetid("", 11)])
    onnx.save(model, folder / "model.onnx")
    cfg = dict(model_type="QuantAxModel", target_hardware="AX620E", npu_mode=npu_mode,
               compiler=dict(npu_perf=True))
    (folder / "config.json").write_text(json.dumps(cfg))


def make_ptq_matmul(folder: Path, m, k, n, dynamic=False):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(303)
    w_fixed = rng.uniform(-1, 1, (k, n)).astype("float32")
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [m, k])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [m, n])
    ports = [x_vi]
    inits = []
    if dynamic:
        ports.append(helper.make_tensor_value_info("w", TensorProto.FLOAT, [k, n]))
    else:
        inits.append(numpy_helper.from_array(w_fixed, "w"))
    node = helper.make_node("MatMul", ["x", "w"], ["y"], name="mm0")
    graph = helper.make_graph([node], "mm", ports, [y_vi], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.save(model, folder / "model.onnx")

    input_cfgs = []
    for p in ports:
        shape = [d.dim_value for d in p.type.tensor_type.shape.dim]
        tp = folder / f"{p.name}.tar"
        with tarfile.open(tp, "w") as tar:
            for idx in range(4):
                arr = rng.uniform(-1, 1, shape).astype("float32")
                buf = io.BytesIO()
                np.save(buf, arr)
                info = tarfile.TarInfo(f"{idx}.npy")
                info.size = buf.tell()
                buf.seek(0)
                tar.addfile(info, buf)
        input_cfgs.append(dict(tensor_name=p.name, calibration_dataset=str(tp),
                               calibration_format="Numpy", calibration_size=4))
    cfg = dict(target_hardware="AX620E", npu_mode="NPU2", compiler=dict(npu_perf=True),
               quant=dict(input_configs=input_cfgs))
    (folder / "config.json").write_text(json.dumps(cfg))


def compile_with_ocm(folder_str: str, ocm_bytes: int):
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


def _worker(args):
    root, name, kind, params, ocm_bytes = args
    folder = root / name
    if kind == "conv":
        make_conv1x1(folder, *params)
    elif kind == "ptq_mm":
        make_ptq_matmul(folder, *params)

    if ocm_bytes is None:
        cmd = [PULSAR, "build", "--input", "model.onnx", "--config", "config.json", "--output_dir", "build"]
    else:
        cmd = [PULSAR_PY, str(Path(__file__).resolve()), "--compile-ocm", str(folder), "--ocm-bytes", str(ocm_bytes)]
    res = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, env=CLEAN_ENV)
    (folder / "build.log").write_text(res.stdout + "\n" + res.stderr)
    if res.returncode != 0 or not (folder / "build/compiled.axmodel").exists():
        err = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "err"
        return f"{name:32s} | FAILED: {err[:75]}"
    st = analyze_ocm_pingpong(folder)
    return (f"{name:32s} | s={st['u_s']:6.1f} c={st['u_c']:6.1f} t={st['u_t']:5.1f} | "
            f"ov={st['ovlp']:6.1f}({st['ovlp_pct']:5.1f}%) sp={st['span']:6.1f} | "
            f"X={st['x_str']:8s} W={st['w_str']:8s} Y={st['y_str']:8s} sw={st['swap']:2d} ddr=({st['ddr_r']//1024}K,{st['ddr_w']//1024}K)")


def main():
    if len(sys.argv) >= 5 and sys.argv[1] == "--compile-ocm":
        compile_with_ocm(sys.argv[2], int(sys.argv[4]))
        return
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    cases = [
        # 1. Small single-tile vs multi-tile threshold
        ("small_M64_K64_N64",         "conv", (8, 8, 64, 64, 1, True, "NPU2", False), None),
        ("small_M256_K64_N64",        "conv", (16, 16, 64, 64, 1, True, "NPU2", False), None),
        ("small_M256_K128_N128",      "conv", (16, 16, 128, 128, 1, True, "NPU2", False), None),
        ("small_M256_K256_N256",      "conv", (16, 16, 256, 256, 1, True, "NPU2", False), None),
        # 2. Large K (Split-K) single MatMul
        ("bigK_M256_K2048_N1024",     "conv", (16, 16, 2048, 1024, 1, True, "NPU2", False), None),
        ("bigK_M1024_K2048_N1024",    "conv", (32, 32, 2048, 1024, 1, True, "NPU2", False), None),
        # 3. 2D PTQ MatMul: static vs dynamic
        ("mm2d_static_1024x512x512",  "ptq_mm", (1024, 512, 512, False), None),
        ("mm2d_static_4096x512x512",  "ptq_mm", (4096, 512, 512, False), None),
        ("mm2d_dyn_1024x512x512",     "ptq_mm", (1024, 512, 512, True), None),
        ("mm2d_dyn_4096x256x256",     "ptq_mm", (4096, 256, 256, True), None),
        ("mm2d_dyn_1024x1024x1024",   "ptq_mm", (1024, 1024, 1024, True), None),
        # 4. OCM squeeze on balanced MatMul (M=16384, K=512, N=512 -> tile=256KB X + 256KB Y + weights)
        ("sqz_ocm2460K_M4096_K512",   "conv", (64, 64, 512, 512, 1, True, "NPU2", False), 2460 * 1024),
        ("sqz_ocm1024K_M4096_K512",   "conv", (64, 64, 512, 512, 1, True, "NPU2", False), 1024 * 1024),
        ("sqz_ocm512K_M4096_K512",    "conv", (64, 64, 512, 512, 1, True, "NPU2", False), 512 * 1024),
        ("sqz_ocm320K_M4096_K512",    "conv", (64, 64, 512, 512, 1, True, "NPU2", False), 320 * 1024),
        ("sqz_ocm224K_M4096_K512",    "conv", (64, 64, 512, 512, 1, True, "NPU2", False), 224 * 1024),
        # 5. OCM squeeze on weight-streaming 6-layer chain (M=256, K=1024, N=1024)
        ("ch_ocm2460K_M256_K1024",    "conv", (16, 16, 1024, 1024, 6, True, "NPU2", False), 2460 * 1024),
        ("ch_ocm768K_M256_K1024",     "conv", (16, 16, 1024, 1024, 6, True, "NPU2", False), 768 * 1024),
        ("ch_ocm512K_M256_K1024",     "conv", (16, 16, 1024, 1024, 6, True, "NPU2", False), 512 * 1024),
        ("ch_ocm384K_M256_K1024",     "conv", (16, 16, 1024, 1024, 6, True, "NPU2", False), 384 * 1024),
        # 6. Multi-layer with intermediate Reshape barrier
        ("ch4_M2048_K256_direct",     "conv", (32, 64, 256, 256, 4, True, "NPU2", False), None),
        ("ch4_M2048_K256_reshape",    "conv", (32, 64, 256, 256, 4, True, "NPU2", True), None),
    ]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for line in pool.map(_worker, [(root, n, k, p, o) for n, k, p, o in cases]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
