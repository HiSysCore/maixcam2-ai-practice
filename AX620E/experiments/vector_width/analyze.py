"""Paired depth subtraction, adjacent-length contrasts and contiguous throughput."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, out, dtype="FP32", workload="mixed"):
    def numeric_cast(x):
        if dtype == "BF16":
            # Board reference uses the upper half of IEEE float32 at each conversion.
            return (x.astype(np.float32).view(np.uint32) & np.uint32(0xffff0000)).view(np.float32)
        if dtype == "S8":
            return x.astype(np.int8).astype(np.float32)
        return x.astype(float)

    out.mkdir(exist_ok=True, parents=True)
    log = np.genfromtxt(root / "latency.csv", names=True, delimiter=",", dtype=None, encoding="utf-8")
    medians, estimate = {}, {}
    checks = []
    for key in sorted(set(log["case"])):
        rows, steps, n = map(int, re.fullmatch(r"r(\d+)_s(\d+)_n(\d+)", key).groups())
        case = root / key
        subset = np.sort(log[log["case"] == key], order=["seed", "round", "repeat"])
        blocks = np.array([(s, r, j) for s in (620, 621) for r in range(24) for j in range(5)])
        np.testing.assert_array_equal(np.column_stack([subset[k] for k in ("seed", "round", "repeat")]), blocks)
        assert np.all(subset["ns"] > 0)
        medians[rows, steps, n] = np.median(subset["ns"].reshape(2, 24, 5), axis=2) / 1000
        debug = case / "build/compiler/debug/subgraph_npu_0/b1"
        with (debug / "op_profile.csv").open() as f:
            ops = list(csv.DictReader(f))
        counts = Counter(op["type"] for op in ops)
        num_mul = 0 if workload == "add" else steps * (2 if workload == "mul" else 1)
        assert counts["AxMul"] == num_mul and counts["AxAdd"] == 2 * steps - num_mul, (key, counts)
        math_ops = [op for op in ops if op["type"] in ("AxMul", "AxAdd")]
        for op in math_ops:
            assert re.findall(r"Tensor\((\w+)", op["inputs"]) == [dtype, dtype], (key, op)
            assert re.findall(r"Tensor\((\w+)", op["outputs"]) == [dtype], (key, op)
        events = json.loads((debug / "trace.json").read_text())["traceEvents"]
        names = {op["op"] + "_0_0" for op in math_ops}
        arithmetic = [e for e in events if e["pid"] == "npu-unchunked" and e["tid"] == "teng0"
                      and e["ph"] == "X" and e["name"] in names]
        assert len(arithmetic) == steps * 2, (key, len(arithmetic))
        estimate[rows, steps, n] = sum(e["dur"] for e in arithmetic)
        graph_text = (case / "build.log").read_text()
        assert graph_text.count("type: GraphType.") == graph_text.count("type: GraphType.NPU") == 1
        def read(name):
            return np.fromfile(case / "input" / (name + ".bin"), np.float32).reshape(rows, -1).astype(float)
        a, b, ref = [numeric_cast(read(name)) for name in ("a", "b", "x")]
        for _ in range(steps):
            ref = numeric_cast(ref + a if workload == "add" else ref * a)
            ref = numeric_cast(ref * b if workload == "mul" else ref + b)
        y = np.fromfile(case / "y.bin", np.float32).reshape(rows, n)
        err = np.max(np.abs(y - ref))
        if dtype == "FP32":
            np.testing.assert_allclose(y, ref, rtol=3e-5, atol=3e-6)
        else:
            np.testing.assert_array_equal(y, ref)
        checks.append(dict(model=key, **{dtype.lower()+"_mul": counts["AxMul"], dtype.lower()+"_add": counts["AxAdd"]},
                           runs=len(subset), max_abs_error=err))
    write_csv(out / "checks.csv", checks)
    costs, summary = {}, []
    for rows, n in sorted({(r, n) for r, _, n in medians}):
        deep, shallow = medians[rows, 24, n], medians[rows, 2, n]
        cost = deep - shallow
        costs[rows, n] = cost
        summary.append(dict(rows=rows, n=n, short_us=np.median(shallow), long_us=np.median(deep),
                            paired_us=np.median(cost), run_a_us=np.median(cost[0]), run_b_us=np.median(cost[1]),
                            trace_us=estimate[rows, 24, n] - estimate[rows, 2, n]))
    write_csv(out / "summary.csv", summary)
    row_data = [r for r in summary if r["rows"] == 128]
    lengths = np.array([r["n"] for r in row_data])
    times = np.array([r["paired_us"] for r in row_data])
    scores = []
    for width in range(2, (16 if dtype == "FP32" else min(64, max(lengths) // 2)) + 1):
        design = np.column_stack([np.ones(len(lengths)), np.ceil(lengths / width)])
        residuals = []
        for i in range(len(lengths)):
            keep = np.arange(len(lengths)) != i
            fit = np.linalg.lstsq(design[keep], times[keep], rcond=None)[0]
            residuals.append(times[i] - design[i] @ fit)
        scores.append(dict(width=width, leave_one_length_out_rmse_us=np.sqrt(np.mean(np.square(residuals)))))
    write_csv(out / "width_fit.csv", scores)
    flat = [r for r in summary if r["rows"] == 1]
    rates = []
    for label in ("paired_us", "run_a_us", "run_b_us", "trace_us"):
        slope, intercept = np.polyfit([r["n"] for r in flat], [r[label] for r in flat], 1)
        rates.append(dict(series=label, us_per_additional_element=slope, intercept_us=intercept,
                          element_ops_per_cycle=44 / (800 * slope)))
    write_csv(out / "throughput.csv", rates)
    # A block, not one of its five warm calls, is the resampling unit.
    rng = np.random.default_rng(620)
    indices = rng.integers(0, 24, (5000, 2, 24))
    contrasts = []
    for n in sorted(lengths):
        if (128, n - 1) not in costs or n in (11, 19, 27):  # these neighboring lengths ran in separate groups
            continue
        diff = costs[128, n] - costs[128, n - 1]
        resampled = diff[np.arange(2)[None, :, None], indices]
        lo, hi = np.quantile(np.median(resampled, axis=(1, 2)), [.025, .975])
        contrasts.append(dict(n_before=n-1, n_after=n, delta_us=np.median(diff), lo95_us=lo,
                              hi95_us=hi, run_a_us=np.median(diff[0]), run_b_us=np.median(diff[1])))
    write_csv(out / "contrasts.csv", contrasts)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.5), layout="constrained")
    for ax, rows, title in zip(axes, (128, 1), ("Row-wise broadcast, 128 rows", f"One contiguous {dtype} vector")):
        pts = [r for r in summary if r["rows"] == rows]
        x = [r["n"] for r in pts]
        ax.plot(x, [r["paired_us"] for r in pts], "o-", markersize=3, color="#165f75", label="Board, paired median")
        ax.plot(x, [r["trace_us"] for r in pts], "s--", markersize=3, color="#a45524", label="Compiler, TENG time")
        ax.set(title=title, xlabel=f"{dtype} elements per row", ylabel="24 steps minus 2 (µs)")
        ax.legend()
        ax.grid(axis="y", alpha=.25)
    fig.savefig(out / "width.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dtype", choices=["FP32", "S8", "BF16"], default="FP32")
    parser.add_argument("--workload", choices=["mixed", "mul", "add"], default="mixed")
    args = parser.parse_args()
    analyze(args.root, args.out, args.dtype, args.workload)
