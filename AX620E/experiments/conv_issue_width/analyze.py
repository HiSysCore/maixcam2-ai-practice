"""Summarize byte-verified board data and contrast it with compiler task costs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


SEEDS = (630, 631)
ROUNDS = 24
REPEATS = 5


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def board_samples(root, models):
    states = (root / "board_state.txt").read_text().splitlines()
    if states != ["800000000", "disable"] * 3:
        raise ValueError(f"Unexpected NPU frequency or vNPU state: {states}")
    for name in {m["case"] for m in models}:
        if (root / name / "y.bin").read_bytes() != (root / name / "reference.bin").read_bytes():
            raise ValueError(f"Board output mismatch: {name}")
    raw = defaultdict(dict)
    expected = {(s, r, j) for s in SEEDS for r in range(ROUNDS) for j in range(REPEATS)}
    for row in read_csv(root / "latency.csv"):
        group = raw[row["family"], row["case"]]
        key = tuple(int(row[k]) for k in ("seed", "round", "repeat"))
        ns = int(row["ns"])
        if key in group or ns <= 0:
            raise ValueError(f"Duplicate or invalid board sample: {row}")
        group[key] = ns
    if set(raw) != {(m["family"], m["case"]) for m in models}:
        raise ValueError("Board timing CSV does not match manifest")
    samples = {}
    for key, group in raw.items():
        if group.keys() != expected:
            raise ValueError(f"Missing or unexpected samples for {key}")
        samples[key] = np.array([group[k] for k in sorted(expected)]).reshape(len(SEEDS), ROUNDS, REPEATS) / 1000
    return samples


def contrast(a, b):
    # A local task comparison is not necessarily an I/O-controlled board comparison.
    axis = a["axis"]
    other_blocks = "ocb" if axis == "cin" else "icb"
    if a["starts"] != b["starts"]:
        return "launch_count_changed"
    if any(a[k] != b[k] for k in ("spatial", "datapath", other_blocks)):
        return "tile_or_datapath_changed"
    return "same_grid"


def interval(delta, boot):
    estimates = np.median(delta[np.arange(len(SEEDS))[None, :, None], boot], axis=(1, 2))
    lo, hi = np.percentile(estimates, (2.5, 97.5))
    return dict(board_delta_us=round(float(np.median(delta)), 6),
                board_lo95_us=round(float(lo), 6), board_hi95_us=round(float(hi), 6))


def fixed_io(root, families, samples, boot):
    chains, contrasts = [], []
    keys = ("starts", "trace_cycles", "weight_loads", "weight_rdma2", "ddr_read_bytes", "ddr_write_bytes",
            "sdma_trace_us", "teng_trace_us")
    for family, rows in families.items():
        pairs = defaultdict(dict)
        for row in rows:
            pairs[row["split"]][int(row["depth"])] = row
        for depth in (4, 12):
            baseline = root / pairs["32"][depth]["case"]
            for pair in pairs.values():
                variant = root / pair[depth]["case"]
                for filename in ("input/x.bin", "reference.bin"):
                    if (baseline / filename).read_bytes() != (variant / filename).read_bytes():
                        raise ValueError(f"Fixed-I/O input or reference changed: {variant}/{filename}")
        deltas, readings = {}, {}
        for split, pair in pairs.items():
            a, b = pair[4], pair[12]
            record = dict(family=family, split=split, short=a["case"], long=b["case"])
            for key in keys:
                record[f"extra_{key}"] = round(float(b[key]) - float(a[key]), 6)
            if record["extra_ddr_read_bytes"] or record["extra_ddr_write_bytes"]:
                raise ValueError(f"Long and short models have different compiled DDR traffic: {family}/{split}")
            if samples:
                readings[split] = (np.median(samples[family, b["case"]], axis=-1)
                                   - np.median(samples[family, a["case"]], axis=-1))
                record.update(interval(readings[split], boot))
            chains.append(record)
            deltas[split] = record
        base = deltas["32"]
        for split, record in deltas.items():
            if split == "32":
                continue
            contrast_row = dict(family=family, baseline="32", split=split)
            for key in keys:
                contrast_row[f"delta_{key}"] = round(record[f"extra_{key}"] - base[f"extra_{key}"], 6)
            if samples:
                contrast_row.update(interval(readings[split] - readings["32"], boot))
            contrasts.append(contrast_row)
    return chains, contrasts


def plot(models, out, board):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows_count = 3 if board else 2
    fig, axes = plt.subplots(rows_count, 2, figsize=(11, 2.65 * rows_count),
                             sharex="col", layout="constrained")
    series = (("conv0_only", 32, "o-", "conv0, 8×32"),
              ("conv0_only", 128, "s-", "conv0, 8×128"),
              ("conv1_only", 128, "x", "conv1, 8×128 cross-check"))
    for col, axis in enumerate(("cin", "cout")):
        for mode, width, fmt, label in series:
            rows = sorted((r for r in models if r["axis"] == axis and r["mode"] == mode
                           and int(r["w"]) == width), key=lambda r: int(r["value"]))
            x = [int(r["value"]) for r in rows]
            for y, key in enumerate(("starts", "trace_cycles", "board_p50_us")[:rows_count]):
                axes[y, col].plot(x, [float(r[key]) for r in rows], fmt, ms=4, label=label)
        for ax, label in zip(axes[:, col], ("CONV launches", "Trace sum (estimated cycles)", "Board P50 (µs)")):
            for edge in (32, 64, 96):
                ax.axvline(edge + 0.5, color="0.6", ls=":", lw=1, zorder=0)
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=.25)
        axes[0, col].set_title("Cin sweep · Cout = 32" if axis == "cin" else "Cout sweep · Cin = 64")
        axes[-1, col].set_xlabel("Input channels" if axis == "cin" else "Output channels")
    axes[1, 0].legend(fontsize=8)
    fig.savefig(out / "sweep.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--compiler-only", action="store_true", help="Do not read or report board data")
    p.add_argument("--plot", action="store_true", help="Also generate sweep.png (requires Matplotlib)")
    args = p.parse_args()
    audit = {r["case"]: r for r in read_csv(args.root / "audit.csv")}
    models = [row | audit[row["case"]] for row in read_csv(args.root / "manifest.csv")]
    samples = {} if args.compiler_only else board_samples(args.root, models)
    args.out.mkdir(parents=True, exist_ok=True)
    families = defaultdict(list)
    for row in models:
        s = samples.get((row["family"], row["case"]))
        if s is not None:
            row.update(board_match=True, samples=s.size,
                       board_p50_us=round(float(np.median(s)), 6),
                       board_p95_us=round(float(np.percentile(s, 95)), 6))
        families[row["family"]].append(row)
    # Resample matched rounds within each seed. Do not treat the five runs
    # in the same burst, or the compiler estimates, as independent timings.
    boot = np.random.default_rng(620).integers(0, ROUNDS, (10000, len(SEEDS), ROUNDS))
    if "split" in models[0]:
        chains, contrasts = fixed_io(args.root, families, samples, boot)
        write_csv(args.out / "models.csv", models)
        write_csv(args.out / "chains.csv", chains)
        write_csv(args.out / "contrasts.csv", contrasts)
        print(f"{len(audit)} unique models, {len(contrasts)} fixed-I/O contrasts, {sum(s.size for s in samples.values())} board timings")
        return
    edges = []
    for family, rows in families.items():
        rows.sort(key=lambda r: int(r["value"]))
        for a, b in zip(rows, rows[1:]):
            if int(b["value"]) - int(a["value"]) != 1:
                continue
            edge = dict(family=family, axis=a["axis"], before=a["value"], after=b["value"],
                        comparison=contrast(a, b), before_icb=a["icb"], after_icb=b["icb"],
                        before_ocb=a["ocb"], after_ocb=b["ocb"], before_starts=a["starts"],
                        after_starts=b["starts"], before_task_cycles=a["task_cycles"],
                        after_task_cycles=b["task_cycles"],
                        delta_sdma_trace_us=round(float(b["sdma_trace_us"]) - float(a["sdma_trace_us"]), 6))
            for key in ("trace_cycles", "weight_loads", "weight_rdma2", "ddr_read_bytes", "ddr_write_bytes"):
                edge[f"delta_{key}"] = int(b[key]) - int(a[key])
            if samples:
                d = np.median(samples[family, b["case"]], axis=-1) - np.median(samples[family, a["case"]], axis=-1)
                edge.update(interval(d, boot))
            edges.append(edge)
    write_csv(args.out / "models.csv", models)
    write_csv(args.out / "edges.csv", edges)
    if args.plot:
        plot(models, args.out, bool(samples))
    print(f"{len(audit)} unique models, {len(edges)} adjacent contrasts, {sum(s.size for s in samples.values())} board timings")


if __name__ == "__main__":
    main()
