"""Measure the S4 addition slope and compare paired length transitions."""
import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analyze import write_csv


def unpack(path, rows, n):
    data = np.fromfile(path, np.uint8)
    assert len(data) == rows * n, path
    v = np.stack([data & 15, data >> 4], axis=-1).ravel()[:rows * n].astype(np.int16)
    return ((v + 8) % 16 - 8).reshape(rows, n)


def analyze(root, out):
    out.mkdir(parents=True, exist_ok=True)
    costs, checks, summary = {}, [], []
    for series in ("main", "deep"):
        folder = root if series == "main" else root / series
        raw = np.genfromtxt(folder / "latency.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
        cases = {}
        for name in sorted(set(raw["case"])):
            rows, s, n = map(int, re.fullmatch(r"r(\d+)_s(\d+)_n(\d+)", name).groups())
            d = folder / name
            sub = np.sort(raw[raw["case"] == name], order=["seed", "round", "repeat"])
            np.testing.assert_array_equal(np.array([(seed, r, j) for seed in (620, 621) for r in range(24) for j in range(5)]),
                                          np.column_stack([sub[k] for k in ("seed", "round", "repeat")]))
            assert np.all(sub["ns"] > 0)
            cases[rows, n, s] = np.median(sub["ns"].reshape(2, 24, 5), axis=2) / 1000
            for sample, filename in (("input", "y.bin"), ("check", "check_y.bin")):
                x = unpack(d / sample / "x.bin", rows, n)
                a, b = [unpack(d / sample / f"{k}.bin", rows, 1 if rows > 1 else n) for k in "ab"]
                reference = x
                for _ in range(s):
                    reference = np.clip(np.clip(reference + a, -8, 7) + b, -8, 7)
                y = unpack(d / filename, rows, n)
                np.testing.assert_array_equal(y, reference)
                if sample == "input":
                    assert np.any(y != x), (d, sample)
            checks.append(dict(series=series, model=name, runs=len(sub), checked_elements=2 * n * rows,
                               max_absolute_error=0))
        depth = 24 if series == "main" else 512
        for rows, n in sorted({(r, n) for r, n, _ in cases}):
            short, long = cases[rows, n, 2], cases[rows, n, depth]
            cost = long - short
            costs[series, rows, n] = cost
            summary.append(dict(series=series, rows=rows, n=n, short_p50_us=np.median(short),
                                long_p50_us=np.median(long), paired_us=np.median(cost),
                                run_a_us=np.median(cost[0]), run_b_us=np.median(cost[1])))
    write_csv(out / "checks.csv", checks)
    write_csv(out / "summary.csv", summary)
    rates = []
    for limit in (4096, 8192):
        pts = [pt for pt in summary if pt["series"] == "main" and pt["rows"] == 1 and pt["n"] <= limit]
        for label in ("paired_us", "run_a_us", "run_b_us"):
            slope, intercept = np.polyfit([p["n"] for p in pts], [p[label] for p in pts], 1)
            rates.append(dict(max_n=limit, estimator=label, slope_us=slope, intercept_us=intercept,
                              element_adds_per_cycle=44 / (800 * slope)))
    write_csv(out / "rates.csv", rates)

    contrasts = []
    rng = np.random.default_rng(620)
    idx = rng.integers(0, 24, (5000, 2, 24))
    groups = [[4,6,8,10,12], [14,16,18,20], [22,24,26,28], [30,32,34], [46,48,50], [62,64,66]]
    for group in groups:
        for a, b in zip(group, group[1:]):
            diff = costs["deep", 1, b] - costs["deep", 1, a]
            boot = np.median(diff[np.arange(2)[None, :, None], idx], axis=(1, 2))
            lo, hi = np.quantile(boot, [.025, .975])
            contrasts.append(dict(before=a, after=b, paired_delta_us=np.median(diff), lo95_us=lo, hi95_us=hi))
    write_csv(out / "contrasts.csv", contrasts)
    samples = [r for r in summary if r["series"]=="deep"]
    x = np.array([s["n"] for s in samples])
    y = np.array([s["paired_us"] for s in samples])
    score = []
    for w in range(2, 33):
        design = np.column_stack([np.ones(len(x)), np.ceil(x / w)])
        errors = []
        for i in range(len(x)):
            keep = np.arange(len(x)) != i
            fit = np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
            errors.append(y[i] - design[i] @ fit)
        score.append(dict(width=w, loo_rmse_us=np.sqrt(np.mean(np.square(errors)))))
    write_csv(out / "width_fit.csv", score)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
    ax.scatter(x, y, label="Board, even lengths", color="#176578")
    grid = np.arange(4, 67)
    design = np.column_stack([np.ones(len(x)), np.ceil(x / 8)])
    offset, step = np.linalg.lstsq(design, y, rcond=None)[0]
    ax.step(grid, offset + step*np.ceil(grid/8), where="post", linestyle="--", color="#b06026", label="Fit: groups of 8")
    ax.set(title="Signed INT4 addition · short vectors", xlabel="Vector length", ylabel="1,020 extra adds (µs)")
    ax.legend()
    pts = [r for r in summary if r["series"]=="main" and r["rows"]==1]
    bx.plot([r["n"] for r in pts], [r["paired_us"] for r in pts], "o-", color="#176578")
    bx.set(title="Contiguous long vectors", xlabel="Vector length", ylabel="44 extra adds (µs)")
    fig.savefig(out / "width.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    analyze(args.root, args.out)
