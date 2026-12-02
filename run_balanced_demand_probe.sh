#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/5d

OUT_DIR="results/demand_live_5d_balanced"
mkdir -p "$OUT_DIR"

python3 ./demand_5d_probe.py \
  --L 3 \
  --jitter 0.02 \
  --m2 -0.5 \
  --lam 0.25 \
  --xi 0.25 \
  --kappa5 0.01 \
  --gamma-vol 0.08 \
  --p-move25 0.5 \
  --geom-attempts 24 \
  --burnin 60 \
  --sweeps 180 \
  --measure-every 5 \
  --seed 521 \
  --out "$OUT_DIR"

python3 - << 'PY'
import csv
import numpy as np

traj_path = "results/demand_live_5d_balanced/demand_trajectory.csv"
with open(traj_path, "r", newline="") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise SystemExit(f"No rows found in {traj_path}")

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

pos_steps = int(np.sum(dn5 > 0))
neg_steps = int(np.sum(dn5 < 0))
zero_steps = int(np.sum(dn5 == 0))

print(f"\n=== Trajectory Summary: {traj_path} ===")
print(f"Samples: {len(rows)} | sweeps: [{sweeps[0]:.0f}, {sweeps[-1]:.0f}]")
print(f"dN5 step counts: positive={pos_steps}, negative={neg_steps}, zero={zero_steps}")
print(f"N5:    start={n5[0]:.0f}, end={n5[-1]:.0f}, min={n5.min():.0f}, max={n5.max():.0f}, mean={n5.mean():.2f}, std={n5.std():.3f}")
print(f"phi2:  start={phi2[0]:.6f}, end={phi2[-1]:.6f}, min={phi2.min():.6f}, max={phi2.max():.6f}, mean={phi2.mean():.6f}, std={phi2.std():.6f}")
print(f"aniso: start={aniso[0]:.6f}, end={aniso[-1]:.6f}, min={aniso.min():.6f}, max={aniso.max():.6f}, mean={aniso.mean():.6f}, std={aniso.std():.6f}")
print(f"Corr(N5, phi2)={safe_corr(n5, phi2):+.4f} | Corr(N5, aniso)={safe_corr(n5, aniso):+.4f} | Corr(phi2, aniso)={safe_corr(phi2, aniso):+.4f}")

print("\nAll samples (sweep, N5, dN5, phi2, slice_anisotropy, acc25, acc52):")
for r in rows:
    print(
        f"  sweep={int(float(r['sweep'])):4d}  N5={int(float(r['n5'])):5d}  "
        f"dN5={int(float(r['delta_n5'])):+3d}  phi2={float(r['phi2']):.6f}  "
        f"aniso={float(r['slice_anisotropy']):.6f}  "
        f"acc25={float(r['acc_25']):.3f}  acc52={float(r['acc52']):.3f}"
    )
PY
