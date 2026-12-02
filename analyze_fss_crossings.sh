#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

python3 - << 'PY'
import csv
import math
import os
import numpy as np

csv_path = "results/fss_kappa5_scan/fss_kappa5_comparison.csv"
if not os.path.exists(csv_path):
    raise SystemExit(f"Missing {csv_path}. Run ./run_fss_kappa5_scan.sh first.")

with open(csv_path, newline="") as f:
    rows = list(csv.DictReader(f))

by_L = {}
for r in rows:
    L = int(float(r["L"]))
    rec = {
        "kappa5": float(r["kappa5"]),
        "n5": float(r["n5_final"]),
        "U4_aniso": float(r["U4_aniso"]),
        "U4_phi2": float(r["U4_phi2"]),
        "chi_aniso": float(r["chi_aniso"]),
        "aniso_mean": float(r["aniso_mean"]),
        "dS_short": float(r["dS_short"]),
        "dS_mid": float(r["dS_mid"]),
        "dS_long": float(r["dS_long"]),
    }
    by_L.setdefault(L, []).append(rec)

for L in by_L:
    by_L[L].sort(key=lambda x: x["kappa5"])

if 3 not in by_L or 4 not in by_L:
    raise SystemExit(f"Expected both L=3 and L=4 in {csv_path}; found L values: {sorted(by_L.keys())}")

r3 = by_L[3]
r4 = by_L[4]

def find_crossings(k3, u3, k4, u4, label):
    # Put both curves onto a common sorted kappa5 grid over their overlap
    k_min = max(min(k3), min(k4))
    k_max = min(max(k3), max(k4))
    if k_min >= k_max:
        print(f"[{label}] No overlapping kappa5 range between L=3 and L=4.")
        return
    grid = np.linspace(k_min, k_max, 2001)
    y3 = np.interp(grid, k3, u3)
    y4 = np.interp(grid, k4, u4)
    diff = y4 - y3

    crossings = []
    for i in range(len(grid) - 1):
        d0, d1 = diff[i], diff[i + 1]
        if math.isnan(d0) or math.isnan(d1):
            continue
        if d0 == 0.0:
            crossings.append((float(grid[i]), float(y3[i])))
        elif d0 * d1 < 0.0:
            # Linear root inside micro-interval
            t = abs(d0) / (abs(d0) + abs(d1))
            kc = float(grid[i] + t * (grid[i + 1] - grid[i]))
            uc = float(y3[i] + t * (y3[i + 1] - y3[i]))
            crossings.append((kc, uc))

    print(f"\n--- {label} Crossing Analysis ---")
    if not crossings:
        print(f"No crossing detected in [{k_min:+.4f}, {k_max:+.4f}].")
        idx_min = int(np.nanargmin(np.abs(diff)))
        print(
            f"Closest approach at kappa5={grid[idx_min]:+.4f}: "
            f"U4(L=3)={y3[idx_min]:+.4f}, U4(L=4)={y4[idx_min]:+.4f}, |diff|={abs(diff[idx_min]):.4f}"
        )
    else:
        for kc, uc in crossings:
            print(f"Crossing at kappa5_c ≈ {kc:+.5f}, U4_c ≈ {uc:+.5f}")

k3_vals = [x["kappa5"] for x in r3]
k4_vals = [x["kappa5"] for x in r4]

print("=== 1. Binder Cumulant U4 Crossing Search (L=3 vs L=4) ===")
find_crossings(k3_vals, [x["U4_aniso"] for x in r3], k4_vals, [x["U4_aniso"] for x in r4], "U4_aniso")
find_crossings(k3_vals, [x["U4_phi2"] for x in r3], k4_vals, [x["U4_phi2"] for x in r4], "U4_phi2")

print("\n=== 2. Susceptibility Scaling (chi_aniso) ===")
common_k = sorted(set(round(x["kappa5"], 6) for x in r3).intersection(round(x["kappa5"], 6) for x in r4))
map3 = {round(x["kappa5"], 6): x for x in r3}
map4 = {round(x["kappa5"], 6): x for x in r4}
for k in common_k:
    a, b = map3[k], map4[k]
    ratio_chi = b["chi_aniso"] / max(1e-12, a["chi_aniso"])
    ratio_n5 = b["n5"] / max(1.0, a["n5"])
    print(
        f"kappa5={k:+6.3f} | N5: {a['n5']:7.0f} -> {b['n5']:7.0f} (x{ratio_n5:.2f}) | "
        f"chi_aniso: {a['chi_aniso']:9.4f} -> {b['chi_aniso']:9.4f} (ratio={ratio_chi:.3f})"
    )

print("\n=== 3. Spectral Dimension Scaling: d_S(short, mid, long) ===")
for k in common_k:
    a, b = map3[k], map4[k]
    print(
        f"kappa5={k:+6.3f} | "
        f"L=3 dS=[{a['dS_short']:6.3f}, {a['dS_mid']:6.3f}, {a['dS_long']:6.3f}] | "
        f"L=4 dS=[{b['dS_short']:6.3f}, {b['dS_mid']:6.3f}, {b['dS_long']:6.3f}]"
    )
PY
