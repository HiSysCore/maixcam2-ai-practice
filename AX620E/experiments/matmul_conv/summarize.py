"""Summarize latency, check board outputs against NumPy and inspect NPU lowering."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from prepare import SIZES


def save_csv(path, data):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def summarize(root, out, same_io=False):
    timings, errors, summaries = [], [], []
    for h, w, k, n in SIZES:
        m = h * w
        for mode in (("fixed",) if same_io else ("dynamic", "fixed")):
            pair = f"m{m}_k{k}_n{n}_{mode}"
            lines = (root / (pair + ".log")).read_text().splitlines()
            for kind in ("mm", "conv"):
                name = f"{pair}_{kind}"
                path = root / name
                if same_io and kind == "mm":
                    path = root.parent / name
                ns = []
                for line in lines:
                    if line.startswith("time," + name + ","):
                        _, _, block, sample, duration = line.split(",")
                        assert (int(block), int(sample)) == divmod(len(ns), 100)
                        timings.append(dict(model=name, block=block, iteration=sample, ns=duration))
                        ns.append(int(duration))
                assert len(ns) == 600 and min(ns) > 0
                us = np.array(ns) / 1000
                outputs = []
                relative_errors = []
                for i in range(3 if mode == "dynamic" else 2):
                    ref = np.load(path / f"ref{i}.npy")
                    raw = (path / f"out{i}.bin").read_bytes()
                    values = np.frombuffer(raw, np.float32)
                    y = values.reshape(m, n) if same_io or kind == "mm" else values.reshape(n, m).T
                    delta = y - ref
                    rel = np.linalg.norm(delta) / np.linalg.norm(ref)
                    assert np.isfinite(rel), (name, i, rel)
                    relative_errors.append(float(rel))
                    if i:
                        assert not np.array_equal(y, outputs[0])
                    outputs.append(y)
                    errors.append(dict(model=name, sample=i, relative_l2=float(rel),
                                       max_absolute=float(np.abs(delta).max()),
                                       output_sha256=hashlib.sha256(raw).hexdigest()))
                debug = path / "build/compiler/debug/subgraph_npu_0/b1/op_profile.csv"
                with debug.open() as stream:
                    types = set(row["type"] for row in csv.DictReader(stream))
                kernels = types & {"AxQuantizedFullyConnected", "AxQuantizedMatMul",
                                   "AxQuantizedConv", "AxDynamicQuantWeightConv"}
                assert len(kernels) == 1, (name, types)
                build_log = (path / "build.log").read_text()
                assert build_log.count("type: GraphType.") == build_log.count("type: GraphType.NPU") == 1
                blocks = np.median(us.reshape(6, 100), axis=1)
                summaries.append(dict(M=m, K=k, N=n, weight=mode, op=kind,
                                      kernel=kernels.pop(), max_relative_l2=max(relative_errors), p50_us=np.median(us),
                                      p95_us=np.percentile(us, 95), block_median_min_us=min(blocks),
                                      block_median_max_us=max(blocks)))
    out.mkdir(exist_ok=True, parents=True)
    for fname, data in (("latency.csv", timings), ("accuracy.csv", errors), ("summary.csv", summaries)):
        save_csv(out / fname, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--same-io", action="store_true")
    args = parser.parse_args()
    summarize(args.root, args.out, args.same_io)
