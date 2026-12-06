"""Analyze MaixCAM2 real-hardware OCM double-buffering verification results."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def bootstrap_ci(a, b, n_boot=4000, seed=42):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    vals = [np.median(np.concatenate([rng.choice(a, len(a), True), rng.choice(b, len(b), True)])) for _ in range(n_boot)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(np.median(np.concatenate([a, b]))), float(lo), float(hi)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    run_dir, out_dir = args.run_dir.resolve(), args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "manifest.csv").open() as f:
        meta = {r["case"]: r for r in csv.DictReader(f)}

    # 1. Verify 100% byte-exact match on board outputs
    for cid in meta:
        yb = (run_dir / cid / "y.bin").read_bytes()
        yr = (run_dir / cid / "reference.bin").read_bytes()
        assert yb == yr, f"Board output mismatch: {cid}"
    print(f"Verified all {len(meta)} MaixCAM2 outputs: 100% byte-exact match!")

    # 2. Load latencies
    raw = defaultdict(list)
    per_case = defaultdict(list)
    with (run_dir / "latency.csv").open() as f:
        for row in csv.DictReader(f):
            us = int(row["ns"]) / 1000.0
            raw[(row["case"], int(row["seed"]), int(row["round"]))].append(us)
            per_case[row["case"]].append(us)
    rmed = {k: float(np.median(v)) for k, v in raw.items()}
    print(f"Loaded {sum(len(v) for v in per_case.values())} board timings across {len(per_case)} models.\n")

    def single_stats(cid):
        s0 = [rmed[(cid, 630, rd)] for rd in range(24)]
        s1 = [rmed[(cid, 631, rd)] for rd in range(24)]
        return bootstrap_ci(s0, s1)

    def delta_stats(c_long, c_short):
        d0 = [rmed[(c_long, 630, rd)] - rmed[(c_short, 630, rd)] for rd in range(24)]
        d1 = [rmed[(c_long, 631, rd)] - rmed[(c_short, 631, rd)] for rd in range(24)]
        return bootstrap_ci(d0, d1)

    rows_out = []
    for cid, m in meta.items():
        p50, lo, hi = single_stats(cid)
        r = dict(m)
        r["board_p50_us"] = round(p50, 2)
        r["board_ci_lo_us"] = round(lo, 2)
        r["board_ci_hi_us"] = round(hi, 2)
        r["board_p95_us"] = round(float(np.percentile(per_case[cid], 95)), 2)
        rows_out.append(r)
    with (out_dir / "models.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)

    # Family 1: Activation streaming 3-way decomposition (M=16384, K=512, N=512)
    t_comb, c_lo, c_hi = single_stats("act_mm_16384x512")
    t_ddr, d_lo, d_hi = single_stats("act_ddr_only_16384x512")
    t_conv, v_lo, v_hi = delta_stats("act_conv_only_d34", "act_conv_only_d2")
    # Adjust t_ddr slightly? Note act_mm reads 8452K+8192K = 16644K vs act_ddr 16384K (+1.59% extra for 256K weights)
    t_serial = t_conv + t_ddr
    t_ideal = max(t_conv, t_ddr)
    real_ovlp_us = t_serial - t_comb
    real_ovlp_pct = real_ovlp_us / min(t_conv, t_ddr) * 100.0
    print("=== 1. ACTIVATION STREAMING DOUBLE BUFFER (M=16384, K=512, N=512: 4.295 GMAC + 16.25 MiB DDR) ===")
    print(f"  Pure CONV (4.295 GMAC, 0 DDR, d34-d2) : {t_conv:7.2f} us [{v_lo:.2f}, {v_hi:.2f}] (trace 2661.8 us)")
    print(f"  Pure DDR  (16.00 MiB R+W, 0 CONV)     : {t_ddr:7.2f} us [{d_lo:.2f}, {d_hi:.2f}] (trace 2636.3 us)")
    print(f"  Serialized sum (CONV + DDR)           : {t_serial:7.2f} us")
    print(f"  Ideal 100% overlap max(CONV, DDR)     : {t_ideal:7.2f} us")
    print(f"  ACTUAL MatMul on MaixCAM2             : {t_comb:7.2f} us [{c_lo:.2f}, {c_hi:.2f}] (trace 2757.1 us, X=4/32*, Y=4/32*)")
    print(f"  ==> REAL HARDWARE OVERLAP = {real_ovlp_us:.2f} us ({real_ovlp_pct:.1f}% of min(CONV, DDR)) | Speedup vs serial = {t_serial/t_comb:.2f}x\n")

    # Family 2: Weight streaming 6-layer delta (M=256, K=1024, N=1024)
    wt_u, wu_lo, wu_hi = delta_stats("wt_unique_d8", "wt_unique_d2")
    wt_r, wr_lo, wr_hi = delta_stats("wt_reused_d8", "wt_reused_d2")
    wt_d6, wd_lo, wd_hi = single_stats("wt_ddr_6mib_ref")
    print("=== 2. WEIGHT STREAMING DOUBLE BUFFER (6 extra layers M=256, K=1024, N=1024: 1.611 GMAC) ===")
    print(f"  Reused weights Δ(d8-d2) (+1.53 MiB DDR) : {wt_r:7.2f} us [{wr_lo:.2f}, {wr_hi:.2f}]")
    print(f"  Unique weights Δ(d8-d2) (+6.09 MiB DDR) : {wt_u:7.2f} us [{wu_lo:.2f}, {wu_hi:.2f}]")
    print(f"  Pure 6.00 MiB DDR reference (Transpose) : {wt_d6:7.2f} us [{wd_lo:.2f}, {wd_hi:.2f}]")
    print(f"  Extra wall time for +4.56 MiB weights   : {wt_u - wt_r:+7.2f} us (vs ~{wt_d6 * (4.56/6.0):.1f} us unhidden!)\n")

    # Family 3: OCM Squeeze Ladder (M=4096, K=512, N=512)
    print("=== 3. OCM SQUEEZE LADDER (M=4096, K=512, N=512 -> 2460K down to 224K) ===")
    sqz_cases = ["sqz_ocm2460k", "sqz_ocm1024k", "sqz_ocm512k", "sqz_ocm320k", "sqz_ocm224k"]
    sqz_p50s = []
    for c in sqz_cases:
        p50, lo, hi = single_stats(c)
        sqz_p50s.append(p50)
        m = meta[c]
        print(f"  {c:14s}: board={p50:7.2f} us [{lo:6.2f}, {hi:6.2f}] | trace={float(m['trace_span_us']):7.1f} us "
              f"ov={m['trace_ovlp_pct']}% | X={m['x_slots']:8s} W={m['w_slots']:8s} Y={m['y_slots']:8s} | DDR_R={int(m['ddr_read_bytes'])//1024}K")

    # Family 4: Stock NPU2 vs NPU1, Split-K, Small single-tile
    print("\n=== 4. STOCK NPU2 vs NPU1 / SPLIT-K / SMALL SINGLE-TILE ===")
    for c in ("stock_npu2_4096x1024", "stock_npu1_4096x1024", "splitk_1024x2048x1024", "small_256x64x64"):
        p50, lo, hi = single_stats(c)
        m = meta[c]
        print(f"  {c:24s}: board={p50:7.2f} us [{lo:6.2f}, {hi:6.2f}] | trace s={m['trace_sdma_us']} c={m['trace_conv_us']} "
              f"ov={m['trace_ovlp_pct']}% sp={m['trace_span_us']} | X={m['x_slots']} W={m['w_slots']} Y={m['y_slots']} DDR_R={int(m['ddr_read_bytes'])//1024}K")

    # Plot 2-panel summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)

    # Panel 1: 3-way decomposition
    bars_x = np.arange(4)
    bars_h = [t_conv / 1000.0, t_ddr / 1000.0, t_serial / 1000.0, t_comb / 1000.0]
    colors = ["#2563eb", "#f59e0b", "#94a3b8", "#16a34a"]
    blabels = ["Pure CONV\n(4.295 GMAC)", "Pure DDR\n(16 MiB R+W)", "No-Overlap Sum\n(CONV + DDR)", "Actual MatMul\n(OCM Ring Buffer)"]
    bs = ax1.bar(bars_x, bars_h, width=0.55, color=colors)
    for b in bs:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.08, f"{b.get_height():.2f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(bars_x)
    ax1.set_xticklabels(blabels, fontsize=8.5)
    ax1.set_ylabel("MaixCAM2 Board Latency (ms)")
    ax1.set_ylim(0, max(bars_h) * 1.18)
    ax1.set_title(f"Real-Hardware Overlap Proof (16384×512×512)\nReal Overlap = {real_ovlp_pct:.1f}% ({t_serial/t_comb:.2f}× vs serialized)")
    ax1.grid(axis="y", alpha=0.3)

    # Panel 2: OCM Squeeze Ladder
    ocm_labels = ["2460 KiB\n(4-slot ring)", "1024 KiB\n(5-slot ring)", "512 KiB\n(2-slot ping-pong)", "320 KiB\n(weights evicted!)", "224 KiB\n(single X)"]
    sx = np.arange(len(sqz_cases))
    scols = ["#16a34a", "#16a34a", "#2563eb", "#dc2626", "#dc2626"]
    bs2 = ax2.bar(sx, [v / 1000.0 for v in sqz_p50s], width=0.55, color=scols)
    for b in bs2:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.05, f"{b.get_height():.2f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(ocm_labels, fontsize=8)
    ax2.set_ylabel("MaixCAM2 Board Latency (ms)")
    ax2.set_ylim(0, max(sqz_p50s) / 1000.0 * 1.18)
    ax2.set_title("OCM Squeeze Cliff on 4096×512×512 MatMul\n(2-slot ping-pong holds until 512 KiB, collapses at 320 KiB)")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "double_buffer_proof.png")
    print(f"\nSaved chart to {out_dir / 'double_buffer_proof.png'}")


if __name__ == "__main__":
    main()
