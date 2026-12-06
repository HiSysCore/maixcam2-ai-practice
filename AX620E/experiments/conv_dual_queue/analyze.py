"""Analyze MaixCAM2 board timings, verify byte-exact outputs, and produce summary tables and plots."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FREQ_MHZ = 800.0


def bootstrap_ci(diffs_a, diffs_b, n_boot=4000, seed=42):
    """Paired round-level median difference bootstrap across 2 seeds (matches conv_mac methodology)."""
    rng = np.random.default_rng(seed)
    a = np.asarray(diffs_a, dtype=float)
    b = np.asarray(diffs_b, dtype=float)
    vals = []
    for _ in range(n_boot):
        sa = rng.choice(a, size=len(a), replace=True)
        sb = rng.choice(b, size=len(b), replace=True)
        vals.append(np.median(np.concatenate([sa, sb])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(np.median(np.concatenate([a, b]))), float(lo), float(hi)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "audit.csv").open() as f:
        audit_rows = {r["case"]: r for r in csv.DictReader(f)}

    # 1. Verify board output byte-exactness against reference.bin
    all_exact = True
    for cid, r in audit_rows.items():
        y_board = (run_dir / cid / "y.bin").read_bytes()
        y_ref = (run_dir / cid / "reference.bin").read_bytes()
        exact = (y_board == y_ref)
        r["board_match"] = exact
        if not exact:
            all_exact = False
            print(f"ERROR: Board output mismatch on {cid}!")
    assert all_exact, "Board output mismatch detected!"
    print(f"Verified all {len(audit_rows)} board y.bin outputs: 100% byte-exact match with integer reference!")

    # 2. Load board timings: family,seed,round,case,repeat,ns
    # Group per (case, seed, round) -> median of 5 repeats (in us)
    raw = defaultdict(list)
    per_case_all = defaultdict(list)
    with (run_dir / "latency.csv").open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            us = int(row["ns"]) / 1000.0
            raw[(row["case"], int(row["seed"]), int(row["round"]))].append(us)
            per_case_all[row["case"]].append(us)

    round_med = {k: float(np.median(v)) for k, v in raw.items()}
    total_samples = sum(len(v) for v in per_case_all.values())
    print(f"Loaded {total_samples} board latency samples across {len(per_case_all)} models.")

    # Save per-model summary
    model_summary = []
    for cid, r in audit_rows.items():
        vals = sorted(per_case_all[cid])
        row_out = dict(r)
        row_out["n_samples"] = len(vals)
        row_out["p50_us"] = round(float(np.median(vals)), 3)
        row_out["p95_us"] = round(float(np.percentile(vals, 95)), 3)
        model_summary.append(row_out)

    with (out_dir / "models.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(model_summary[0]))
        w.writeheader()
        w.writerows(model_summary)

    # 3. Compute matched chain differentials for isolation families
    fams = []
    seen = set()
    for r in audit_rows.values():
        if r["family"] not in seen:
            seen.add(r["family"])
            fams.append(r["family"])

    iso_rows = []
    print("\n=== ISOLATION RESULTS (Matched Chain Delta: d_long - d_short, 0 extra DDR) ===")
    for fam in fams:
        if fam == "stock_asym_h64_c64":
            continue
        fam_rows = [r for r in audit_rows.values() if r["family"] == fam]
        depths = sorted({int(r["depth"]) for r in fam_rows})
        d_s, d_l = depths[0], depths[1]
        h = int(fam_rows[0]["h"])
        w = int(fam_rows[0]["w"])
        c = int(fam_rows[0]["c"])
        kh = int(fam_rows[0]["kh"])
        kw = int(fam_rows[0]["kw"])
        prec = fam_rows[0]["prec"]
        delta_layers = d_l - d_s
        delta_macs = delta_layers * h * w * c * c * kh * kw

        mode_stats = {}
        for mode in ("both", "conv0_only", "conv1_only"):
            c_s = f"{fam}_{mode}_d{d_s}"
            c_l = f"{fam}_{mode}_d{d_l}"
            r_s, r_l = audit_rows[c_s], audit_rows[c_l]
            assert r_s["ddr_read_bytes"] == r_l["ddr_read_bytes"], (fam, mode, "DDR read mismatch")
            assert r_s["ddr_write_bytes"] == r_l["ddr_write_bytes"], (fam, mode, "DDR write mismatch")
            assert int(r_s["swap_events"]) == 0 and int(r_l["swap_events"]) == 0

            d630 = [round_med[(c_l, 630, rd)] - round_med[(c_s, 630, rd)] for rd in range(24)]
            d631 = [round_med[(c_l, 631, rd)] - round_med[(c_s, 631, rd)] for rd in range(24)]
            med_us, lo_us, hi_us = bootstrap_ci(d630, d631)
            mac_per_cyc = delta_macs / (med_us * FREQ_MHZ)
            mac_lo = delta_macs / (hi_us * FREQ_MHZ)
            mac_hi = delta_macs / (lo_us * FREQ_MHZ)
            tr_delta = float(r_l["trace_union_us"]) - float(r_s["trace_union_us"])
            mode_stats[mode] = dict(
                delta_us=med_us, ci_lo_us=lo_us, ci_hi_us=hi_us,
                mac_per_cyc=mac_per_cyc, mac_lo=mac_lo, mac_hi=mac_hi,
                trace_delta_us=tr_delta,
                mc_c0_delta=int(r_l["mc_conv0"]) - int(r_s["mc_conv0"]),
                mc_c1_delta=int(r_l["mc_conv1"]) - int(r_s["mc_conv1"]),
                tiles_l=r_l["tiles"],
            )

        speedup_c0 = mode_stats["conv0_only"]["delta_us"] / mode_stats["both"]["delta_us"]
        speedup_c1 = mode_stats["conv1_only"]["delta_us"] / mode_stats["both"]["delta_us"]
        sym_ratio = mode_stats["conv0_only"]["delta_us"] / mode_stats["conv1_only"]["delta_us"]

        print(f"\n[{fam}] ({prec}, {kh}x{kw}, d={d_l}-{d_s}, ΔMACs={delta_macs:,})")
        for m in ("both", "conv0_only", "conv1_only"):
            s = mode_stats[m]
            print(f"  {m:11s}: ΔP50={s['delta_us']:7.2f} us [{s['ci_lo_us']:6.2f}, {s['ci_hi_us']:6.2f}] | "
                  f"trace Δ={s['trace_delta_us']:6.2f} us | "
                  f"MAC/cyc={s['mac_per_cyc']:7.1f} [{s['mac_lo']:6.1f}, {s['mac_hi']:6.1f}] | "
                  f"Δjobs(c0={s['mc_c0_delta']:3d}, c1={s['mc_c1_delta']:3d})")
        print(f"  ==> Dual speedup vs conv0_only: {speedup_c0:.3f}x | vs conv1_only: {speedup_c1:.3f}x | conv0/conv1 symmetry: {sym_ratio:.4f}")

        for m in ("both", "conv0_only", "conv1_only"):
            s = mode_stats[m]
            iso_rows.append(dict(
                family=fam, prec=prec, h=h, w=w, c=c, kh=kh, kw=kw,
                d_short=d_s, d_long=d_l, delta_macs=delta_macs, mode=m,
                delta_p50_us=round(s["delta_us"], 3),
                ci_lo_us=round(s["ci_lo_us"], 3),
                ci_hi_us=round(s["ci_hi_us"], 3),
                trace_delta_us=round(s["trace_delta_us"], 3),
                mac_per_cycle=round(s["mac_per_cyc"], 1),
                mac_ci_lo=round(s["mac_lo"], 1),
                mac_ci_hi=round(s["mac_hi"], 1),
                mc_c0_delta=s["mc_c0_delta"],
                mc_c1_delta=s["mc_c1_delta"],
                speedup_vs_both=round(s["delta_us"] / mode_stats["both"]["delta_us"], 4),
            ))

    with (out_dir / "isolation_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(iso_rows[0]))
        w.writeheader()
        w.writerows(iso_rows)

    # 4. Stock Pulsar2 asymmetric cross-check (W=16, 17, 18)
    print("\n=== STOCK PULSAR2 ASYMMETRIC CROSS-CHECK (H=64, C=64, 1x1, d=18-2) ===")
    asym_rows = []
    asym_deltas = {}
    for w_val in (16, 17, 18):
        c_s = f"stock_asym_h64_c64_w{w_val}_d2"
        c_l = f"stock_asym_h64_c64_w{w_val}_d18"
        r_s, r_l = audit_rows[c_s], audit_rows[c_l]
        d630 = [round_med[(c_l, 630, rd)] - round_med[(c_s, 630, rd)] for rd in range(24)]
        d631 = [round_med[(c_l, 631, rd)] - round_med[(c_s, 631, rd)] for rd in range(24)]
        med_us, lo_us, hi_us = bootstrap_ci(d630, d631)
        asym_deltas[w_val] = (d630, d631, med_us)
        tr_c0 = float(r_l["trace_conv0_us"]) - float(r_s["trace_conv0_us"])
        tr_c1 = float(r_l["trace_conv1_us"]) - float(r_s["trace_conv1_us"])
        tr_un = float(r_l["trace_union_us"]) - float(r_s["trace_union_us"])
        print(f"  W={w_val}: ΔP50={med_us:7.2f} us [{lo_us:6.2f}, {hi_us:6.2f}] | "
              f"trace Δ(c0={tr_c0:6.2f}, c1={tr_c1:6.2f}, union={tr_un:6.2f}) | tiles={r_l['tiles']}")
        asym_rows.append(dict(
            w=w_val, delta_p50_us=round(med_us, 3), ci_lo_us=round(lo_us, 3), ci_hi_us=round(hi_us, 3),
            trace_c0_delta_us=round(tr_c0, 3), trace_c1_delta_us=round(tr_c1, 3),
            trace_union_delta_us=round(tr_un, 3), tiles_d18=r_l["tiles"],
        ))
    for w1, w2 in ((16, 17), (17, 18)):
        dd630 = [b - a for a, b in zip(asym_deltas[w1][0], asym_deltas[w2][0])]
        dd631 = [b - a for a, b in zip(asym_deltas[w1][1], asym_deltas[w2][1])]
        step, lo, hi = bootstrap_ci(dd630, dd631)
        print(f"  Step W={w1}->{w2}: {step:+7.2f} us [{lo:+6.2f}, {hi:+6.2f}]")

    with (out_dir / "stock_asym_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asym_rows[0]))
        w.writeheader()
        w.writerows(asym_rows)


if __name__ == "__main__":
    main()
