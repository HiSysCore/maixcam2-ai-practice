"""Generate and compile the AX620E CONV dual-queue isolation experiment suite."""
import argparse
import csv
import json
import os
import runpy
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

PULSAR_CLI = os.environ.get("PULSAR2", "pulsar2")
PULSAR_PY = os.environ.get(
    "PULSAR_PY",
    str(Path(__file__).resolve().parents[3] / "maixcam2-qwen35-2b/qwen-2b-inference/compiler/pulsar-python"),
)

TYPES = {
    "S4": (TensorProto.INT4, ml_dtypes.int4, -8, 7, 0),
    "U8": (TensorProto.UINT8, np.uint8, 0, 255, 128),
    "S8": (TensorProto.INT8, np.int8, -128, 127, 0),
}

# (group_name, prec, h, w, c, kh, kw, d_short, d_long, modes)
FAMILIES = [
    ("w8a8_1x1_h16_w256_c32", "u8_s8", 16, 256, 32, 1, 1, 2, 10, ("both", "conv0_only", "conv1_only")),
    ("w8a8_1x1_h2_w128_c128", "u8_s8", 2, 128, 128, 1, 1, 2, 18, ("both", "conv0_only", "conv1_only")),
    ("w8a8_1x1_h16_w128_c64", "u8_s8", 16, 128, 64, 1, 1, 2, 18, ("both", "conv0_only", "conv1_only")),
    ("w8a8_3x3_h8_w64_c64",   "u8_s8", 8, 64, 64, 3, 3, 2, 10, ("both", "conv0_only", "conv1_only")),
    ("w4a8_1x1_h16_w256_c64", "u8_s4", 16, 256, 64, 1, 1, 2, 18, ("both", "conv0_only", "conv1_only")),
    ("w4a4_1x1_h16_w256_c128","s4_s4", 16, 256, 128, 1, 1, 2, 18, ("both", "conv0_only", "conv1_only")),
]

STOCK_ASYM = [
    ("stock_asym_h64_c64", "u8_s8", 64, w, 64, 1, 1, d, "stock")
    for w in (16, 17, 18) for d in (2, 18)
]


def encode_tensor(dtype_name: str, arr: np.ndarray) -> bytes:
    if dtype_name == "S4":
        assert arr.size % 2 == 0
        n = arr.reshape(-1).astype(np.uint8) & 0xF
        return (n[::2] | (n[1::2] << 4)).tobytes()
    return arr.astype(TYPES[dtype_name][1]).tobytes()


def make_model_and_ref(folder: Path, prec: str, h: int, w: int, c: int, kh: int, kw: int, depth: int):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "input").mkdir(exist_ok=True)

    act_t, wt_t, wrap_io = {
        "u8_s8": ("U8", "S8", False),
        "u8_s4": ("U8", "S4", False),
        "s4_s4": ("S4", "S4", True),
    }[prec]
    io_t = "S8" if wrap_io else act_t
    lo, hi, zp = TYPES[act_t][2], TYPES[act_t][3], TYPES[act_t][4]

    rng_x = np.random.default_rng(623)
    x_signed = rng_x.integers(-2, 3, (1, h, w, c), dtype=np.int32)

    weights = []
    for seed in (701, 702)[:min(2, depth)]:
        wt = np.random.default_rng(seed).choice([-1, 1], size=(c, c, kh, kw)).astype(np.int32)
        weights.append(wt)

    initial = [
        numpy_helper.from_array(wt.astype(TYPES[wt_t][1]), f"w{i}")
        for i, wt in enumerate(weights)
    ]

    ph, pw = kh // 2, kw // 2
    in_port = helper.make_tensor_value_info("x", TYPES[io_t][0], [1, h, w, c])
    ports = [in_port]
    nodes = []
    prev = "x"
    if wrap_io:
        prev = "x_cast"
        nodes.append(helper.make_node("AxCast", ["x"], [prev], name="cast_in", to=act_t))
        ports.append(helper.make_tensor_value_info(prev, TYPES[act_t][0], [1, h, w, c]))
    ref = x_signed.copy()
    for i in range(depth):
        out_name = "y" if (i == depth - 1 and not wrap_io) else f"v{i}"
        nodes.append(helper.make_node(
            "AxQuantizedConv", [prev, f"w{i % 2}"], [out_name],
            name=f"conv{i}", ksize=[kh, kw], stride=[1, 1], dilation=[1, 1],
            padding=[ph, ph, pw, pw], group=1, layout="NHWC",
            input_dtype=act_t, input_scales=[1.0], input_zeropoints=[zp],
            weight_dtype=wt_t, weight_scales=[1.0] * c,
            output_dtype=act_t, output_scales=[1.0], output_zeropoints=[zp],
            quant_method=0,
        ))
        ports.append(helper.make_tensor_value_info(out_name, TYPES[act_t][0], [1, h, w, c]))
        prev = out_name
        padded = np.pad(ref, ((0, 0), (ph, ph), (pw, pw), (0, 0)))
        wt = weights[i % 2]
        sums = np.zeros((1, h, w, c), dtype=np.int32)
        for a in range(kh):
            for b in range(kw):
                sums += padded[:, a:a + h, b:b + w, :] @ wt[:, :, a, b].T
        ref = np.clip(sums + zp, lo, hi) - zp

    if wrap_io:
        nodes.append(helper.make_node("AxCast", [prev], ["y"], name="cast_out", to=io_t))
        ports.append(helper.make_tensor_value_info("y", TYPES[io_t][0], [1, h, w, c]))

    assert ref.min() < ref.max(), f"Degenerate output in {folder}"
    graph = helper.make_graph(nodes, "ax-model", [ports[0]], [ports[-1]], initial, value_info=ports[1:-1])
    ir_ver = 9 if (act_t == "S4" or wt_t == "S4") else 6
    model = helper.make_model(graph, producer_name="Pulsar2", ir_version=ir_ver,
                              opset_imports=[helper.make_opsetid("", 11)])
    onnx.save(model, folder / "model.onnx")
    cfg = dict(model_type="QuantAxModel", target_hardware="AX620E", npu_mode="NPU2",
               compiler=dict(npu_perf=True))
    (folder / "config.json").write_text(json.dumps(cfg))
    (folder / "input/x.bin").write_bytes(encode_tensor(io_t, x_signed + zp))
    (folder / "reference.bin").write_bytes(encode_tensor(io_t, ref + zp))


def compile_single_worker(folder_str: str, mode: str):
    """Run inside a dedicated pulsar-python subprocess to compile with isolated queue mode."""
    from axnn.backend.ax620e import spec
    main_py = str(Path(os.environ["QWEN35_PULSAR2_PACKAGE"]).expanduser().resolve()
                  / "pulsar2/axnn/yamain/main.py")
    folder = Path(folder_str)
    orig_env = spec.envs["VERIF_2VNPU"]
    orig_eus = list(spec.EUs)
    if mode in ("conv0_only", "conv1_only"):
        spec.envs["VERIF_2VNPU"] = spec.Env(
            memory_bases=orig_env.memory_bases,
            memory_limits=orig_env.memory_limits,
            eu_list=[spec.Kind.CONV, spec.Kind.TENG, spec.Kind.SDMA],
            ddr_bandwidth_limit=orig_env.ddr_bandwidth_limit,
            vnpu_type=orig_env.vnpu_type,
            npu_core_num=orig_env.npu_core_num,
        )
        drop = "conv1" if mode == "conv0_only" else "conv0"
        spec.EUs[:] = [e for e in orig_eus if e.dump_name != drop]
    sys.argv = [
        main_py, "build",
        "--input", str(folder / "model.onnx"),
        "--config", str(folder / "config.json"),
        "--output_dir", str(folder / "build"),
    ]
    os.chdir(folder)
    try:
        runpy.run_path(main_py, run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            raise


def build_case_subprocess(args):
    folder, mode = args
    if (folder / "build/compiled.axmodel").exists():
        return folder.name + " (cached)"
    log_path = folder / "build.log"
    if mode == "stock":
        clean_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
        cmd = [PULSAR_CLI, "build", "--input", "model.onnx", "--config", "config.json", "--output_dir", "build"]
        res = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, env=clean_env)
    else:
        cmd = [PULSAR_PY, str(Path(__file__).resolve()), "--compile-one", str(folder), "--mode", mode]
        clean_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
        res = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, env=clean_env)
    log_path.write_text(res.stdout + "\n" + res.stderr)
    if res.returncode != 0 or not (folder / "build/compiled.axmodel").exists():
        raise RuntimeError(f"Build failed for {folder.name} ({mode}):\n{res.stderr[-600:]}")
    return folder.name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--compile-one", type=str)
    parser.add_argument("--mode", type=str)
    args = parser.parse_args()

    if args.compile_one:
        compile_single_worker(args.compile_one, args.mode)
        return

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    groups = {}
    tasks = []

    for fam, prec, h, w, c, kh, kw, d_s, d_l, modes in FAMILIES:
        for mode in modes:
            for d in (d_s, d_l):
                cid = f"{fam}_{mode}_d{d}"
                folder = root / cid
                make_model_and_ref(folder, prec, h, w, c, kh, kw, d)
                rows.append(dict(case=cid, family=fam, mode=mode, prec=prec, h=h, w=w, c=c, kh=kh, kw=kw, depth=d))
                groups.setdefault(fam, []).append(cid)
                tasks.append((folder, mode))

    for fam, prec, h, w, c, kh, kw, d, mode in STOCK_ASYM:
        cid = f"{fam}_w{w}_d{d}"
        folder = root / cid
        make_model_and_ref(folder, prec, h, w, c, kh, kw, d)
        rows.append(dict(case=cid, family=fam, mode=mode, prec=prec, h=h, w=w, c=c, kh=kh, kw=kw, depth=d))
        groups.setdefault(fam, []).append(cid)
        tasks.append((folder, mode))

    with (root / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    (root / "groups.txt").write_text("\n".join(f"{fam} {' '.join(cids)}" for fam, cids in groups.items()) + "\n")
    print(f"Prepared {len(tasks)} models in {root}. Compiling with {args.jobs} workers...", flush=True)

    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for done_name in pool.map(build_case_subprocess, tasks):
            print(f"  built {done_name}", flush=True)
    print("All models built successfully!", flush=True)


if __name__ == "__main__":
    main()
