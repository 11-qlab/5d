#!/usr/bin/env bash
set -euo pipefail

python3 ./nx5_fss_engine.py \
  --engine ./nx5_coupled_engine.py \
  --L-list 3 4 \
  --m2 -0.5 \
  --lam 0.25 \
  --xi 0.20 \
  --kappa5 0.01 \
  --gamma-vol 0.10 \
  --step 0.55 \
  --geom-attempts 6 \
  --burnin 80 \
  --sweeps 200 \
  --measure-every 5 \
  --seed 521 \
  --out results/exp17_fss_scan

echo "Experiment 17 complete."
