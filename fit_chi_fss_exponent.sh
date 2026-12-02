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
    by_L.setdefault(L, {})[round(float(r["kappa5"]), 6)] = {
        "kappa5": float(r["kappa5"]),
        "n5": float(r["n5_final"]),
        "chi_aniso": float(r["chi_aniso"]),
        "U4_aniso": float(r["U4_aniso"]),
    }

if 3 not in by_L or 4 not in by_L:
    raise SystemExit(f"Need both L=3 and L=4 in {csv_path}; found {sorted(by_L.keys())}")

common_k = sorted(set(by_L[3].keys()).intersection(by_L[4].keys()))
if not common_k:
    raise SystemExit("No overlapping kappa5 values between L=3 and L=4.")

print("=== Effective Volume Scaling Exponent of chi_aniso (L=3 -> L=4) ===")
print(
    f"{'kappa5':>7s}  {'N5(L3)':>7s}  {'N5(L4)':>8s}  {'chi(L3)':>10s}  "
    f"{'chi(L4)':>10s}  {'rho_N5':>8s}  {'gamma/nu~5rho':>13s}  {'Regime Hint'}"
)

rhos = []
for k in common_k:
    a = by_L[3][k]
    b = by_L[4][k]
    if a["chi_aniso"] > 0 and b["chi_aniso"] > 0 and a["n5"] > 0 and b["n5"] > 0:
        ln_n = math.log(b["n5"] / a["n5"])
        ln_c = math.log(b["chi_aniso"] / a["chi_aniso"])
        rho = ln_c / ln_n if abs(ln_n) > 1e-12 else float("nan")
        g_over_nu = 5.0 * rho if not math.isnan(rho) else float("nan")
    else:
        rho = float("nan")
        g_over_nu = float("nan")

    if math.isnan(rho):
        hint = "non-positive/missing chi"
    elif rho > 1.15:
        hint = "strong 1st-order / super-extensive"
    elif 0.85 <= rho <= 1.15:
        hint = "1st-order-like (rho ~ 1 in N5)"
    elif 0.0 < rho < 0.85:
        hint = "sub-linear / 2nd-order candidate"
    else:
        hint = "damped / non-divergent"

    if not math.isnan(rho):
        rhos.append((k, rho, g_over_nu, b["chi_aniso"]))

    print(
        f"{k:+7.3f}  {a['n5']:7.0f}  {b['n5']:8.0f}  {a['chi_aniso']:10.4f}  "
        f"{b['chi_aniso']:10.4f}  {rho:+8.4f}  {g_over_nu:+13.4f}  {hint}"
    )

if rhos:
    best_k, best_rho, best_gnu, max_chi4 = max(rhos, key=lambda t: t[3])
    mean_rho = float(np.mean([t[1] for t in rhos]))
    print("\n--- Summary ---")
    print(f"Mean rho_N5 across scanned kappa5: {mean_rho:+.4f} (5*mean_rho = {5.0*mean_rho:+.4f})")
    print(
        f"Peak chi_aniso(L=4) at kappa5={best_k:+.3f}: "
        f"rho_N5={best_rho:+.4f}, implied gamma/nu ≈ {best_gnu:+.4f}"
    )
PY
