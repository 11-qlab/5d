#!/usr/bin/env bash
set -euo pipefail

python3 ./demand_5d_probe.py \
  --L 3 \
  --jitter 0.03 \
  --m2 -0.5 \
  --lam 0.20 \
  --xi 1.20 \
  --kappa5 0.01 \
  --gamma-vol 0.06 \
  --pin-strength 2.50 \
  --pin-width 0.80 \
  --geom-attempts 16 \
  --burnin 80 \
  --sweeps 240 \
  --measure-every 4 \
  --seed 2026 \
  --out results/demand_defect_burst

echo "Demand defect burst complete."
