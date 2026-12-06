"""Check arithmetic and timing, then plot board and compiler measurements separately."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def analyze(root, dest, degree=30, baseline30=None):
    dest.mkdir(parents=True, exist_ok=True)
    timing = np.genfromtxt(root / "latency.csv", delimiter=",", names=True, dtype=int)
    if len(timing) != 380 or min(timing["ns"]) <= 0:
        raise ValueError("Expected 380 positive timings")
    summary = []
    for n in range(2, 21):
        d = root / f"n{n:02d}"
        matches = timing[timing["n"] == n]
        if list(matches["round"]) != list(range(1, 21)):
            raise ValueError(f"Incomplete rounds for {n}")
        us = matches["ns"] / 1000
        debug = d / "build/compiler/debug/subgraph_npu_0/b1"
        rows = list(csv.DictReader((debug / "op_profile.csv").read_text().splitlines()))
        ops = Counter(row["type"] for row in rows)
        arithmetic = [row for row in rows if row["type"] in ("AxAdd", "AxMul")]
        if (ops["AxAdd"], ops["AxMul"]) != (degree, degree + 1) or any("FP32" not in row["outputs"] for row in arithmetic):
            raise ValueError(f"Unexpected lowering for {n}")
        trace = json.loads((debug / "trace.json").read_text())["traceEvents"]
        events = [e for e in trace if e["pid"] == "npu-unchunked" and e["ph"] == "X" and e["tid"] == "teng0"]
        # Match by op name; avoid assuming the shorter event is a multiply.
        ns_by_op = {}
        for kind in ("AxMul", "AxAdd"):
            op_names = {row["op"] + "_0_0" for row in arithmetic if row["type"] == kind}
            selected = [e for e in events if e["name"] in op_names]
            durations = {e["dur"] * 1000 for e in selected}
            if len(selected) != ops[kind] or len(durations) != 1:
                raise ValueError(f"Inconsistent {kind} tasks at n={n}")
            ns_by_op[kind] = durations.pop()

        max_rel = 0
        outputs = []
        for i in (0, 1):
            x = np.fromfile(d / f"sample{i}/x.bin", np.float32).astype(np.float64)
            y = np.fromfile(d / f"y{i}.bin", np.float32)
            if x.shape != (n,) or y.shape != (n,):
                raise ValueError(f"Invalid buffer size for n={n}")
            reference = sum(x**k / math.factorial(k) for k in range(degree + 1))
            np.testing.assert_allclose(y, reference, rtol=1e-5, atol=0)
            outputs.append(y)
            max_rel = max(max_rel, float(np.max(np.abs(y - reference) / reference)))
        if np.array_equal(*outputs):
            raise ValueError(f"Unchanged output at n={n}")
        summary.append(dict(n=n, runs=len(us), mean_us=np.mean(us), p10_us=np.percentile(us, 10),
                            p50_us=np.median(us), p90_us=np.percentile(us, 90),
                            min_us=min(us), max_us=max(us), trace_mul_ns=ns_by_op["AxMul"],
                            trace_add_ns=ns_by_op["AxAdd"], max_relative_error=max_rel))
    with (dest / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    ns = [s["n"] for s in summary]
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 6.2), sharex=True, layout="constrained")
    p50 = np.array([s["p50_us"] for s in summary])
    a.errorbar(ns, p50, yerr=[p50 - [s["p10_us"] for s in summary],
                              [s["p90_us"] for s in summary] - p50],
               fmt="o", capsize=3, color="#176a80", label="Median and P10–P90 (20 calls)")
    if baseline30 is not None:
        baseline = np.genfromtxt(baseline30, delimiter=",", names=True, dtype=int)
        medians = []
        for n in ns:
            samples = baseline[baseline["n"] == n]
            if list(samples["round"]) != list(range(1, 21)) or min(samples["ns"]) <= 0:
                raise ValueError(f"Incomplete baseline for {n}")
            medians.append(np.median(samples["ns"]) / 1000)
        a.plot(ns, medians, "s--", markersize=3, color="#555555", label="Degree 30 baseline median")
    a.set(title=f"MaixCAM2 board · degree {degree} · synchronous inference", ylabel="Latency (µs)")
    a.legend(loc="upper right")
    for key, label, color in [("trace_mul_ns", "Mul", "#78529c"), ("trace_add_ns", "Add", "#a84d22")]:
        b.step(ns, [s[key] for s in summary], where="post", color=color, label=label)
        b.scatter(ns, [s[key] for s in summary], s=15, color=color)
    b.set(title="Pulsar2 cycle model · duration per FP32 TENG task", ylabel="Estimated time (ns)",
          xlabel="Vector length n", xticks=ns)
    b.legend(loc="upper left", ncols=2)
    for ax in (a, b):
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(dest / "latency.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--degree", type=int, choices=(30, 80), default=30)
    parser.add_argument("--baseline30", type=Path, help="Optional degree-30 latency CSV")
    args = parser.parse_args()
    analyze(args.root, args.dest, args.degree, args.baseline30)
