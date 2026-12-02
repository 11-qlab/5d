#!/usr/bin/env bash
set -euo pipefail

python3 - << 'PY'
import csv
import numpy as np

path = "results/demand_live_5d/demand_trajectory.csv"
with open(path, "r", newline="") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise SystemExit(f"No rows found in {path}")

sweeps = np.array([float(r["sweep"]) for r in rows])
n5 = np.array([float(r["n5"]) for r in rows])
dn5 = np.array([float(r["delta_n5"]) for r in rows])
phi2 = np.array([float(r["phi2"]) for r in rows])
aniso = np.array([float(r["slice_anisotropy"]) for r in rows])
acc25 = np.array([float(r["acc_25"]) for r in rows])
acc52 = np.array([float(r["acc_52"]) for r in rows])

def safe_corr(a, b):
    if np.std(a) < 1e-15 or np.std(b) < 1e-15:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])

print(f"Samples: {len(rows)} | sweep range: [{sweeps[0]:.0f}, {sweeps[-1]:.0f}]")
print(f"N5:   start={n5[0]:.0f}, end={n5[-1]:.0f}, min={n5.min():.0f}, max={n5.max():.0f}, mean={n5.mean():.2f}, std={n5.std():.3f}")
print(f"phi2: start={phi2[0]:.6f}, end={phi2[-1]:.6f}, min={phi2.min():.6f}, max={phi2.max():.6f}, mean={phi2.mean():.6f}")
print(f"aniso:start={aniso[0]:.6f}, end={aniso[-1]:.6f}, min={aniso.min():.6f}, max={aniso.max():.6f}, mean={aniso.mean():.6f}")
print(f"Corr(N5, phi2)={safe_corr(n5, phi2):.4f} | Corr(N5, aniso)={safe_corr(n5, aniso):.4f} | Corr(phi2, aniso)={safe_corr(phi2, aniso):.4f}")
print("\nFirst 8 & last 8 rows (sweep, n5, delta_n5, phi2, slice_anisotropy, acc_25, acc_52):")
sample_idx = list(range(min(8, len(rows)))) + list(range(max(0, len(rows) - 8), len(rows)))
for idx in sorted(set(sample_idx)):
    r = rows[idx]
    print(
        f"  sweep={int(float(r['sweep'])):4d}  N5={int(float(r['n5'])):5d}  "
        f"dN5={int(float(r['delta_n5'])):+3d}  phi2={float(r['phi2']):.6f}  "
        f"aniso={float(r['slice_anisotropy']):.6f}  acc25={float(r['acc_25']):.3f}  acc52={float(r['acc_52']):.3f}"
    )
PY
